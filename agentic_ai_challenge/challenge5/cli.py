import argparse
import os
import sys
from pathlib import Path

import boto3
from botocore.config import Config
from dotenv import load_dotenv

from .eval_ablation import generate_golden_set, run_ablation_suite
from .rag_pipeline import run_rag_turn
from .retriever import HybridRetriever

load_dotenv(override=True)

CHAT_MODEL = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
EMBED_MODEL = os.getenv("BEDROCK_EMBED_MODEL_ID", "local-tfidf")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
REQUEST_TIMEOUT = int(os.getenv("BEDROCK_TIMEOUT", "180"))

PACKAGE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PACKAGE_DIR / "data"
DEFAULT_POLICIES_DIR = DATA_DIR / "policies"
DEFAULT_CATALOG_PATH = DATA_DIR / "catalog.csv"

OUT_DIR = PROJECT_ROOT / "outputs_challenge5"
DEFAULT_INDEX_PATH = OUT_DIR / "index_structured.json"
DEFAULT_GOLDEN_PATH = OUT_DIR / "golden_set.json"


def _get_bedrock_client():
    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        raise RuntimeError("Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY in .env")
    return boto3.client(
        "bedrock-runtime",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        config=Config(read_timeout=REQUEST_TIMEOUT, connect_timeout=30),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 5 - Advanced RAG, Measured (AWS Bedrock)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. INGEST
    p_ingest = subparsers.add_parser("ingest", help="Build structure-aware hybrid index")
    p_ingest.add_argument("--policies-dir", type=Path, default=DEFAULT_POLICIES_DIR)
    p_ingest.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    p_ingest.add_argument("--no-catalog", action="store_true", help="Exclude catalog.csv")
    p_ingest.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    p_ingest.add_argument("--embed-model", default=EMBED_MODEL)

    # 2. ASK
    p_ask = subparsers.add_parser("ask", help="Ask a single question using Advanced RAG")
    p_ask.add_argument("question")
    p_ask.add_argument("--model", default=CHAT_MODEL)
    p_ask.add_argument("--embed-model", default=EMBED_MODEL)
    p_ask.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    p_ask.add_argument("--no-rerank", action="store_true")
    p_ask.add_argument("--debug", action="store_true")

    # 3. CHAT
    p_chat = subparsers.add_parser("chat", help="Interactive chat with query rewriting")
    p_chat.add_argument("--model", default=CHAT_MODEL)
    p_chat.add_argument("--embed-model", default=EMBED_MODEL)
    p_chat.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    p_chat.add_argument("--no-rerank", action="store_true")
    p_chat.add_argument("--debug", action="store_true")

    # 4. INIT-GOLDEN
    p_golden = subparsers.add_parser("init-golden", help="Generate 40-question Golden Set")
    p_golden.add_argument("--model", default=CHAT_MODEL)
    p_golden.add_argument("--embed-model", default=EMBED_MODEL)
    p_golden.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    p_golden.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    p_golden.add_argument("--count", type=int, default=40)

    # 5. ABLATE
    p_ablate = subparsers.add_parser("ablate", help="Run full ablation study & print table")
    p_ablate.add_argument("--policies-dir", type=Path, default=DEFAULT_POLICIES_DIR)
    p_ablate.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    p_ablate.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    p_ablate.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p_ablate.add_argument("--model", default=CHAT_MODEL)
    p_ablate.add_argument("--embed-model", default=EMBED_MODEL)
    p_ablate.add_argument("--skip-faithfulness", action="store_true", help="Faster retrieval-only metrics")

    args = parser.parse_args()
    client = _get_bedrock_client()

    if args.command == "ingest":
        retriever = HybridRetriever(args.index, client, embed_model=args.embed_model)
        stats = retriever.build_index(
            policies_dir=args.policies_dir,
            catalog_path=None if args.no_catalog else args.catalog,
            mode="structured",
        )
        print(f"Indexed {stats['files']} policy files -> {stats['total_chunks']} total chunks in {args.index}")
        return 0

    if args.command == "ask":
        retriever = HybridRetriever(args.index, client, embed_model=args.embed_model, rerank_model=args.model)
        res = run_rag_turn(
            question=args.question,
            retriever=retriever,
            bedrock_client=client,
            chat_model=args.model,
            use_rerank=not args.no_rerank,
            debug=args.debug,
        )
        print(f"\nDesk: {res['answer']}\n")
        return 0

    if args.command == "chat":
        retriever = HybridRetriever(args.index, client, embed_model=args.embed_model, rerank_model=args.model)
        history: list[dict[str, str]] = []
        print("\nDesk Advanced RAG Chat (AWS Bedrock + Hybrid + Rerank). Type /exit to quit.\n")
        while True:
            try:
                q = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not q:
                continue
            if q == "/exit":
                break
            res = run_rag_turn(
                question=q,
                retriever=retriever,
                bedrock_client=client,
                chat_model=args.model,
                history=history,
                use_rewrite=True,
                use_rerank=not args.no_rerank,
                debug=args.debug,
            )
            print(f"\nDesk: {res['answer']}\n")
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": res["answer"]})
        return 0

    if args.command == "init-golden":
        retriever = HybridRetriever(args.index, client, embed_model=args.embed_model)
        generate_golden_set(
            retriever=retriever,
            bedrock_client=client,
            model=args.model,
            golden_path=args.golden,
            target_count=args.count,
        )
        return 0

    if args.command == "ablate":
        run_ablation_suite(
            policies_dir=args.policies_dir,
            catalog_path=args.catalog,
            golden_path=args.golden,
            out_dir=args.out_dir,
            bedrock_client=client,
            embed_model=args.embed_model,
            chat_model=args.model,
            skip_faithfulness=args.skip_faithfulness,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())