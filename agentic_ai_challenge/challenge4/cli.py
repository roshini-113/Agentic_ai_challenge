import argparse
import os
import sys
from pathlib import Path

import boto3
from botocore.config import Config
from dotenv import load_dotenv

from .rag import answer_question, interactive_rag_chat
from .vector_store import PolicyVectorStore

load_dotenv(override=True)

CHAT_MODEL = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
EMBED_MODEL = os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
REQUEST_TIMEOUT = int(os.getenv("BEDROCK_TIMEOUT", "180"))

PACKAGE_DIR = Path(__file__).resolve().parent.parent       # .../agentic_ai_challenge/agentic_ai_challenge
PROJECT_ROOT = PACKAGE_DIR.parent                         # .../agentic_ai_challenge
DEFAULT_POLICIES_DIR = PACKAGE_DIR / "data" / "policies"
DEFAULT_DB_PATH = PROJECT_ROOT / "chroma_db_c4"


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 4 - Naive RAG (AWS Bedrock)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. INGEST
    p_ingest = subparsers.add_parser("ingest", help="Chunk, embed, and store policies/ in ChromaDB")
    p_ingest.add_argument("--policies-dir", type=Path, default=DEFAULT_POLICIES_DIR)
    p_ingest.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    p_ingest.add_argument("--embed-model", default=EMBED_MODEL)

    # 2. ASK
    p_ask = subparsers.add_parser("ask", help="Ask a grounded policy question")
    p_ask.add_argument("question", help="User question")
    p_ask.add_argument("--model", default=CHAT_MODEL)
    p_ask.add_argument("--embed-model", default=EMBED_MODEL)
    p_ask.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    p_ask.add_argument("--top-k", type=int, default=4)
    p_ask.add_argument("--debug", action="store_true", help="Print retrieved chunks and similarity scores")

    # 3. CHAT
    p_chat = subparsers.add_parser("chat", help="Interactive RAG chat")
    p_chat.add_argument("--model", default=CHAT_MODEL)
    p_chat.add_argument("--embed-model", default=EMBED_MODEL)
    p_chat.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    p_chat.add_argument("--top-k", type=int, default=4)
    p_chat.add_argument("--debug", action="store_true", help="Print retrieved chunks and similarity scores")

    args = parser.parse_args()

    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        print("Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY in .env", file=sys.stderr)
        return 1

    client = boto3.client(
        "bedrock-runtime",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        config=Config(read_timeout=REQUEST_TIMEOUT, connect_timeout=30),
    )

    if args.command == "ingest":
        store = PolicyVectorStore(
            db_path=args.db_path,
            bedrock_client=client,
            embed_model=args.embed_model,
        )
        stats = store.ingest_directory(args.policies_dir)
        print("\n--- Ingest Summary ---")
        print(f"Files processed : {stats['files_processed']}")
        print(f"Chunks upserted : {stats['chunks_upserted']}")
        print(f"Stale removed   : {stats['stale_removed']}")
        print(f"Total DB chunks : {stats['total_in_db']}")
        return 0

    if args.command == "ask":
        store = PolicyVectorStore(
            db_path=args.db_path,
            bedrock_client=client,
            embed_model=args.embed_model,
        )
        answer_question(
            question=args.question,
            store=store,
            bedrock_client=client,
            chat_model=args.model,
            top_k=args.top_k,
            debug=args.debug,
        )
        return 0

    if args.command == "chat":
        store = PolicyVectorStore(
            db_path=args.db_path,
            bedrock_client=client,
            embed_model=args.embed_model,
        )
        interactive_rag_chat(
            store=store,
            bedrock_client=client,
            chat_model=args.model,
            top_k=args.top_k,
            debug=args.debug,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())