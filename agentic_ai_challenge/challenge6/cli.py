import argparse
import os
import sys
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from dotenv import load_dotenv

from ..challenge5.retriever import HybridRetriever
from .runner import run_single_round_tools
from .tools import MeridianToolbox

load_dotenv(override=True)

CHAT_MODEL = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
EMBED_MODEL = os.getenv("BEDROCK_EMBED_MODEL_ID", "local-tfidf")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
REQUEST_TIMEOUT = int(os.getenv("BEDROCK_TIMEOUT", "600"))

PACKAGE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PACKAGE_DIR / "data"

DEFAULT_DB_PATH = DATA_DIR / "orders.db"
DEFAULT_CATALOG_PATH = DATA_DIR / "catalog.csv"
DEFAULT_POLICIES_DIR = DATA_DIR / "policies"

C5_INDEX_PATH = PROJECT_ROOT / "outputs_challenge5" / "index_structured.json"
OUT_DIR = PROJECT_ROOT / "outputs_challenge6"
DEFAULT_LOG_PATH = OUT_DIR / "tool_calls.jsonl"


def _get_bedrock_client() -> Any:
    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        raise RuntimeError("Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY in .env")
    return boto3.client(
        "bedrock-runtime",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        config=Config(read_timeout=REQUEST_TIMEOUT, connect_timeout=30),
    )


def build_toolbox(client: Any, embed_model: str, vague: bool) -> MeridianToolbox:
    retriever = HybridRetriever(C5_INDEX_PATH, client, embed_model=embed_model)
    if not retriever.records and DEFAULT_POLICIES_DIR.exists():
        retriever.build_index(policies_dir=DEFAULT_POLICIES_DIR, catalog_path=None, mode="structured")
    return MeridianToolbox(
        db_path=DEFAULT_DB_PATH,
        catalog_path=DEFAULT_CATALOG_PATH,
        retriever=retriever,
        vague_mode=vague,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 6 - Tool Calling (AWS Bedrock)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ASK
    p_ask = subparsers.add_parser("ask", help="Ask a single question with tool calling")
    p_ask.add_argument("question")
    p_ask.add_argument("--model", default=CHAT_MODEL)
    p_ask.add_argument("--embed-model", default=EMBED_MODEL)
    p_ask.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    p_ask.add_argument("--debug", action="store_true", help="Print tool calls and outputs")
    p_ask.add_argument("--vague", action="store_true", help="STRETCH: Use bad vague tool descriptions")

    # CHAT
    p_chat = subparsers.add_parser("chat", help="Interactive tool-calling chat")
    p_chat.add_argument("--model", default=CHAT_MODEL)
    p_chat.add_argument("--embed-model", default=EMBED_MODEL)
    p_chat.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    p_chat.add_argument("--debug", action="store_true")
    p_chat.add_argument("--vague", action="store_true")

    args = parser.parse_args()
    client = _get_bedrock_client()
    toolbox = build_toolbox(client, args.embed_model, args.vague)

    if args.command == "ask":
        answer = run_single_round_tools(
            question=args.question,
            toolbox=toolbox,
            bedrock_client=client,
            model=args.model,
            log_path=args.log,
            debug=args.debug,
        )
        print(f"\nDesk: {answer}\n")
        return 0

    if args.command == "chat":
        print("\nDesk Tool-Calling Chat (AWS Bedrock Single-Round). Type /exit to quit.\n")
        while True:
            try:
                q = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not q:
                continue
            if q == "/exit":
                break
            answer = run_single_round_tools(
                question=q,
                toolbox=toolbox,
                bedrock_client=client,
                model=args.model,
                log_path=args.log,
                debug=args.debug,
            )
            print(f"\nDesk: {answer}\n")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())