import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from dotenv import load_dotenv

from ..challenge5.retriever import HybridRetriever
from .agent import AgentConfig, run_agent_loop
from .tools import AgentToolbox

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
OUTBOX_DIR = PROJECT_ROOT / "outbox"
OUT_DIR = PROJECT_ROOT / "outputs_challenge7"
TRACE_PATH = OUT_DIR / "last_trace.json"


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 7 - The Agent Loop From Scratch (AWS Bedrock)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_run = subparsers.add_parser("run", help="Run the multi-step agent loop on a goal")
    p_run.add_argument("goal", help="Task or question for the agent")
    p_run.add_argument("--model", default=CHAT_MODEL)
    p_run.add_argument("--embed-model", default=EMBED_MODEL)
    p_run.add_argument("--max-steps", type=int, default=10)
    p_run.add_argument("--max-tokens", type=int, default=16000)
    p_run.add_argument("--timeout", type=float, default=300.0)
    p_run.add_argument("--plan", action="store_true", help="STRETCH: Enable manage_todo planning tool")

    args = parser.parse_args()
    client = _get_bedrock_client()

    retriever = HybridRetriever(C5_INDEX_PATH, client, embed_model=args.embed_model)
    if not retriever.records and DEFAULT_POLICIES_DIR.exists():
        retriever.build_index(policies_dir=DEFAULT_POLICIES_DIR, catalog_path=None, mode="structured")

    toolbox = AgentToolbox(
        db_path=DEFAULT_DB_PATH,
        catalog_path=DEFAULT_CATALOG_PATH,
        retriever=retriever,
        outbox_dir=OUTBOX_DIR,
        enable_todo=args.plan,
    )

    if args.command == "run":
        cfg = AgentConfig(
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            max_seconds=args.timeout,
        )
        res = run_agent_loop(
            goal=args.goal,
            toolbox=toolbox,
            bedrock_client=client,
            model=args.model,
            config=cfg,
            live_trace=True,
        )

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        TRACE_PATH.write_text(
            json.dumps(
                {
                    "goal": args.goal,
                    "stop_reason": res.stop_reason,
                    "steps_taken": res.steps_taken,
                    "total_tokens": res.total_tokens,
                    "elapsed_sec": res.elapsed_sec,
                    "trace": res.trace,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(f"\nDesk:\n{res.final_answer}\n")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())