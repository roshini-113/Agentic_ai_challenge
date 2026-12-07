import json
import random
from pathlib import Path
from typing import Any

from .rag_pipeline import run_rag_turn
from .retriever import HybridRetriever


def _converse_json(
    bedrock_client: Any,
    model_id: str,
    prompt: str,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Call Bedrock Converse and parse a JSON object from the assistant response."""
    resp = bedrock_client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max_tokens},
    )
    blocks = resp["output"]["message"].get("content", [])
    raw_text = "".join(blk.get("text", "") for blk in blocks).strip()
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(raw_text[start : end + 1])
    except json.JSONDecodeError:
        return {}


def generate_golden_set(
    retriever: HybridRetriever,
    bedrock_client: Any,
    model: str,
    golden_path: Path,
    target_count: int = 40,
) -> list[dict[str, Any]]:
    """Generate a golden evaluation set of Q&A pairs grounded in indexed chunks."""
    if not retriever.records:
        raise RuntimeError("Retriever index is empty. Run `ingest` first.")

    golden_path.parent.mkdir(parents=True, exist_ok=True)
    sampled = list(retriever.records)
    random.Random(42).shuffle(sampled)

    golden_items: list[dict[str, Any]] = []
    for rec in sampled:
        if len(golden_items) >= target_count:
            break

        prompt = (
            "Generate ONE specific factual question that can ONLY be answered using the passage below, "
            "along with the exact expected answer.\n"
            f"Passage ID: {rec['id']}\n"
            f"Passage Text:\n{rec['text'][:1200]}\n\n"
            'Return ONLY valid JSON: {"question": "...", "expected_answer": "..."}'
        )
        parsed = _converse_json(bedrock_client, model, prompt, max_tokens=512)
        q = (parsed.get("question") or "").strip()
        ans = (parsed.get("expected_answer") or "").strip()
        if q and ans:
            golden_items.append(
                {
                    "id": f"q_{len(golden_items) + 1:02d}",
                    "question": q,
                    "expected_answer": ans,
                    "expected_chunk_id": rec["id"],
                    "expected_source": rec["source"],
                }
            )
            print(f"[{len(golden_items)}/{target_count}] Generated question for {rec['id']}")

    golden_path.write_text(
        json.dumps(golden_items, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {len(golden_items)} golden questions to {golden_path}")
    return golden_items


def _judge_faithfulness(
    bedrock_client: Any,
    model: str,
    question: str,
    context_text: str,
    answer: str,
) -> float:
    """Score faithfulness (0.0 to 1.0) of the generated answer against retrieved context."""
    prompt = (
        "Score how faithfully the Answer is supported by the Retrieved Context on a scale of 0 to 10 "
        "(10 = every claim is directly supported by the context, 0 = hallucinated or contradicts context).\n"
        f"Question: {question}\n\n"
        f"Retrieved Context:\n{context_text[:2500]}\n\n"
        f"Answer:\n{answer}\n\n"
        'Return ONLY valid JSON: {"score": 9}'
    )
    parsed = _converse_json(bedrock_client, model, prompt, max_tokens=128)
    try:
        raw_score = float(parsed.get("score", 0.0))
        return max(0.0, min(1.0, raw_score / 10.0))
    except (TypeError, ValueError):
        return 0.0


def run_ablation_suite(
    policies_dir: Path,
    catalog_path: Path,
    golden_path: Path,
    out_dir: Path,
    bedrock_client: Any,
    embed_model: str,
    chat_model: str,
    skip_faithfulness: bool = False,
) -> None:
    """Compare Fixed-Chunk Dense vs. Structured Dense vs. Hybrid vs. Hybrid+Rerank."""
    if not golden_path.exists():
        raise FileNotFoundError(f"Golden set not found at {golden_path}. Run `init-golden` first.")

    golden_items: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed_idx_path = out_dir / "index_fixed.json"
    struct_idx_path = out_dir / "index_structured.json"

    fixed_ret = HybridRetriever(fixed_idx_path, bedrock_client, embed_model=embed_model, rerank_model=chat_model)
    if not fixed_ret.records:
        fixed_ret.build_index(policies_dir=policies_dir, catalog_path=catalog_path, mode="fixed")

    struct_ret = HybridRetriever(struct_idx_path, bedrock_client, embed_model=embed_model, rerank_model=chat_model)
    if not struct_ret.records:
        struct_ret.build_index(policies_dir=policies_dir, catalog_path=catalog_path, mode="structured")

    configs = [
        ("1. Fixed + Dense", fixed_ret, False, False),
        ("2. Structured + Dense", struct_ret, False, False),
        ("3. Structured + Hybrid", struct_ret, True, False),
        ("4. Structured + Hybrid + Rerank", struct_ret, True, True),
    ]

    summary_rows: list[dict[str, Any]] = []

    for label, retriever, use_hybrid, use_rerank in configs:
        recall_hits = 0
        mrr_total = 0.0
        faith_total = 0.0

        for item in golden_items:
            q = item["question"]
            target_id = item["expected_chunk_id"]
            target_src = item["expected_source"]

            res = run_rag_turn(
                question=q,
                retriever=retriever,
                bedrock_client=bedrock_client,
                chat_model=chat_model,
                use_hybrid=use_hybrid,
                use_rerank=use_rerank,
                top_k=5,
                debug=False,
            )
            hits = res["hits"]

            # Match by exact chunk ID (for structured) or source file (for fixed chunks)
            rank_found = 0
            for rank, h in enumerate(hits, start=1):
                if h["id"] == target_id or (retriever is fixed_ret and h["source"] == target_src):
                    rank_found = rank
                    break

            if rank_found > 0:
                recall_hits += 1
                mrr_total += 1.0 / rank_found

            if not skip_faithfulness:
                ctx = "\n\n".join(h["text"] for h in hits)
                faith_total += _judge_faithfulness(bedrock_client, chat_model, q, ctx, res["answer"])

        n = max(1, len(golden_items))
        row = {
            "variant": label,
            "recall_at_5": round((recall_hits / n) * 100, 1),
            "mrr_at_5": round(mrr_total / n, 3),
            "faithfulness": "skipped" if skip_faithfulness else round((faith_total / n) * 100, 1),
        }
        summary_rows.append(row)

    print("\n=== Challenge 5 Ablation Results ===")
    print(f"{'Pipeline Variant':<32} | {'Recall@5':>9} | {'MRR@5':>7} | {'Faithfulness':>12}")
    print("-" * 70)
    for r in summary_rows:
        faith_str = f"{r['faithfulness']}%" if isinstance(r["faithfulness"], float) else r["faithfulness"]
        print(f"{r['variant']:<32} | {r['recall_at_5']:>8.1f}% | {r['mrr_at_5']:>7.3f} | {faith_str:>12}")

    report_path = out_dir / "ablation_report.json"
    report_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nSaved full report to {report_path}")