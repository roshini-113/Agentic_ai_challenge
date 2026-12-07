import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .chunking import Chunk, catalog_chunks, fixed_size_chunks, structure_aware_chunks

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenizes text while keeping hyphenated SKUs like MS-VLV-0200 intact."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if "-" in tok:
            expanded.extend(tok.split("-"))
    return expanded


def _sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(val * b.get(term, 0.0) for term, val in a.items())
    na = math.sqrt(sum(val * val for val in a.values()))
    nb = math.sqrt(sum(val * val for val in b.values()))
    return dot / (na * nb) if (na > 0.0 and nb > 0.0) else 0.0


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: Counter[str] = Counter()
        self.doc_lens: list[int] = []
        self.avgdl: float = 0.0
        self.term_freqs: list[Counter[str]] = []
        self.N: int = 0

    def fit(self, documents: list[str]) -> None:
        self.N = len(documents)
        self.term_freqs = []
        self.doc_lens = []
        self.doc_freqs = Counter()

        for doc in documents:
            tokens = tokenize(doc)
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf.keys():
                self.doc_freqs[term] += 1

        self.avgdl = sum(self.doc_lens) / self.N if self.N > 0 else 1.0

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        scores = [0.0] * self.N
        if self.N == 0 or not q_tokens:
            return scores

        for term in q_tokens:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
            for idx in range(self.N):
                tf = self.term_freqs[idx].get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        return scores


class HybridRetriever:
    def __init__(
        self,
        index_path: Path,
        bedrock_client: Any = None,
        embed_model: str = "local-tfidf",
        rerank_model: str = "global.anthropic.claude-sonnet-5-5",
    ):
        self.index_path = index_path
        self.bedrock = bedrock_client
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.records: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}
        self.bm25 = BM25Index()
        if self.index_path.exists():
            self.load()

    def _tfidf_vec(self, text: str) -> dict[str, float]:
        tokens = tokenize(text)
        if not tokens:
            return {}
        tf = Counter(tokens)
        total = len(tokens)
        return {
            term: (count / total) * self.idf.get(term, 1.0)
            for term, count in tf.items()
        }

    def build_index(
        self,
        policies_dir: Path,
        catalog_path: Path | None = None,
        mode: str = "structured",
    ) -> dict[str, int]:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        files = sorted(
            [p for p in policies_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
        )

        all_chunks: list[Chunk] = []
        for f in files:
            if mode == "fixed":
                all_chunks.extend(fixed_size_chunks(f))
            else:
                all_chunks.extend(structure_aware_chunks(f))

        if catalog_path and catalog_path.exists():
            all_chunks.extend(catalog_chunks(catalog_path))

        n_docs = max(1, len(all_chunks))
        df: Counter[str] = Counter()
        tokenized_docs = [tokenize(c.text) for c in all_chunks]
        for toks in tokenized_docs:
            for term in set(toks):
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        self.records = []
        for chunk in all_chunks:
            rec = chunk.to_dict()
            rec["tfidf"] = self._tfidf_vec(chunk.text)
            self.records.append(rec)

        self.index_path.write_text(
            json.dumps({"idf": self.idf, "records": self.records}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.bm25.fit([r["text"] for r in self.records])
        return {"files": len(files), "total_chunks": len(self.records)}

    def load(self) -> None:
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "records" in raw:
            self.idf = raw.get("idf", {})
            self.records = raw.get("records", [])
        else:
            self.records = raw
        self.bm25.fit([r["text"] for r in self.records])

    def _llm_rerank(self, query: str, candidates: list[dict[str, Any]], top_n: int = 5) -> list[dict[str, Any]]:
        if not candidates or self.bedrock is None:
            return candidates[:top_n]

        passages = []
        for idx, c in enumerate(candidates):
            snippet = c["text"][:650].replace("\n", " ")
            passages.append(f"[{idx}] ({c['id']}): {snippet}")

        prompt = (
            "Score how directly each passage answers the user query on a scale of 0 to 10 "
            "(10 = exact answer/SKU/rule, 0 = completely irrelevant).\n"
            f"Query: {query}\n\n"
            "Passages:\n" + "\n".join(passages) + "\n\n"
            'Return ONLY valid JSON in this exact format: {"scores": [{"idx": 0, "score": 8}, ...]}'
        )

        try:
            resp = self.bedrock.converse(
                modelId=self.rerank_model,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 1024},
            )
            raw_text = "".join(
                blk.get("text", "") for blk in resp["output"]["message"].get("content", [])
            ).strip()
            start = raw_text.find("{")
            end = raw_text.rfind("}")
            parsed = json.loads(raw_text[start : end + 1]) if (start != -1 and end != -1) else {}
            score_map = {
                int(item["idx"]): float(item["score"])
                for item in parsed.get("scores", [])
                if "idx" in item and "score" in item
            }
            for idx, c in enumerate(candidates):
                c["rerank_score"] = score_map.get(idx, 0.0)
            candidates.sort(key=lambda x: (x["rerank_score"], x["score"]), reverse=True)
        except Exception:
            for c in candidates:
                c["rerank_score"] = c["score"]

        return candidates[:top_n]

    def search(
        self,
        query: str,
        top_k: int = 5,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        prefer_latest_date: bool = True,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        if not self.records:
            return []

        q_vec = self._tfidf_vec(query)
        dense_scores = [_sparse_cosine(q_vec, r.get("tfidf", {})) for r in self.records]
        dense_ranked = sorted(range(len(self.records)), key=lambda i: dense_scores[i], reverse=True)

        if use_hybrid:
            bm25_scores = self.bm25.score_all(query)
            bm25_ranked = sorted(range(len(self.records)), key=lambda i: bm25_scores[i], reverse=True)

            dense_rank_pos = {doc_idx: rank + 1 for rank, doc_idx in enumerate(dense_ranked)}
            bm25_rank_pos = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_ranked)}

            fused: list[tuple[int, float]] = []
            for idx in range(len(self.records)):
                rrf_score = (1.0 / (rrf_k + dense_rank_pos[idx])) + (1.0 / (rrf_k + bm25_rank_pos[idx]))
                fused.append((idx, rrf_score))
            fused.sort(key=lambda x: x[1], reverse=True)
        else:
            fused = [(idx, dense_scores[idx]) for idx in dense_ranked]

        pool_size = 15 if use_rerank else top_k
        candidates: list[dict[str, Any]] = []
        for idx, base_score in fused[:pool_size]:
            rec = self.records[idx]
            candidates.append(
                {
                    "id": rec["id"],
                    "citation": f"[{rec['id']}]",
                    "source": rec["source"],
                    "doc_title": rec["doc_title"],
                    "section": rec["section"],
                    "effective_date": rec["effective_date"],
                    "score": round(base_score, 5),
                    "dense_sim": round(dense_scores[idx], 4),
                    "text": rec["text"],
                }
            )

        if use_rerank:
            candidates = self._llm_rerank(query, candidates, top_n=top_k)

        if prefer_latest_date and len(candidates) > 1:
            dates = sorted({c["effective_date"] for c in candidates if c["effective_date"] != "1970-01-01"})
            if len(dates) > 1:
                latest_date = dates[-1]
                for c in candidates:
                    if c["effective_date"] == latest_date:
                        c["date_boosted"] = True
                        c["final_rank_score"] = c.get("rerank_score", c["score"]) + 1.5
                    else:
                        c["date_boosted"] = False
                        c["final_rank_score"] = c.get("rerank_score", c["score"])
                candidates.sort(key=lambda x: x["final_rank_score"], reverse=True)

        return candidates[:top_k]