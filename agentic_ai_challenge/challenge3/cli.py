import argparse
import os
import sys
from pathlib import Path

import boto3
from botocore.config import Config
from dotenv import load_dotenv

from .evaluator import (
    audit_skus_against_catalog,
    generate_label_template,
    print_accuracy_report,
)
from .extractor import batch_extract

load_dotenv(override=True)

MODEL = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
REQUEST_TIMEOUT = int(os.getenv("BEDROCK_TIMEOUT", "180"))

PACKAGE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_DIR.parent

DATA_DIR = PACKAGE_DIR / "data"
DEFAULT_EMAILS_DIR = DATA_DIR / "emails"
DEFAULT_CATALOG_PATH = DATA_DIR / "catalog.csv"

OUT_DIR = PROJECT_ROOT / "outputs_challenge3"
DEFAULT_RESULTS_PATH = OUT_DIR / "results.jsonl"
DEFAULT_REVIEW_PATH = OUT_DIR / "needs_review.jsonl"
DEFAULT_LABELS_PATH = OUT_DIR / "ground_truth.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 3 - Structured Outputs (AWS Bedrock)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_extract = subparsers.add_parser("extract", help="Extract structured JSON from all emails")
    p_extract.add_argument("--model", default=MODEL)
    p_extract.add_argument("--emails-dir", type=Path, default=DEFAULT_EMAILS_DIR)
    p_extract.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    p_extract.add_argument("--review", type=Path, default=DEFAULT_REVIEW_PATH)

    p_init = subparsers.add_parser("init-labels", help="Create 15-email template for hand-labeling")
    p_init.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    p_init.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    p_init.add_argument("--count", type=int, default=15)

    p_eval = subparsers.add_parser("evaluate", help="Compute field-level accuracy")
    p_eval.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    p_eval.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)

    p_audit = subparsers.add_parser("audit-skus", help="Verify extracted SKUs against catalog.csv")
    p_audit.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    p_audit.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)

    args = parser.parse_args()

    if args.command == "extract":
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
        batch_extract(
            client=client,
            emails_dir=args.emails_dir,
            results_path=args.output,
            review_path=args.review,
            model=args.model,
        )
        return 0

    if args.command == "init-labels":
        generate_label_template(
            results_path=args.results,
            labels_path=args.labels,
            count=args.count,
        )
        return 0

    if args.command == "evaluate":
        print_accuracy_report(
            results_path=args.results,
            labels_path=args.labels,
        )
        return 0

    if args.command == "audit-skus":
        audit_skus_against_catalog(
            results_path=args.results,
            catalog_path=args.catalog,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())