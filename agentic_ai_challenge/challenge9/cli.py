import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import run_context_engineered_agent
from .memory_tools import DynamicToolbox

load_dotenv(override=True)

PACKAGE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PACKAGE_DIR / "data"
OUT_DIR = PROJECT_ROOT / "outputs_challenge9"


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 9 - Context Engineering & Memory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run agent with context budget & persistent memory")
    p_run.add_argument("goal")
    p_run.add_argument("--max-steps", type=int, default=60)
    p_run.add_argument("--compact-at", type=int, default=3500)
    p_run.add_argument("--baseline", action="store_true", help="Disable optimizations (54 tools upfront, no compaction/cache)")

    args = parser.parse_args()

    toolbox = DynamicToolbox(
        db_path=DATA_DIR / "orders.db",
        catalog_path=DATA_DIR / "catalog.csv",
        scratchpad_path=OUT_DIR / "notes.md",
        memory_path=OUT_DIR / "customers.json",
        blob_dir=OUT_DIR / "blobs",
        load_all_upfront=args.baseline,
    )

    answer, meter = run_context_engineered_agent(
        goal=args.goal,
        toolbox=toolbox,
        max_steps=args.max_steps,
        compact_threshold_tokens=args.compact_at,
        enable_caching=not args.baseline,
        apply_hygiene=not args.baseline,
        enable_compaction=not args.baseline,
    )

    meter.print_table("Baseline (Unoptimized)" if args.baseline else "Context-Engineered Run")
    print(f"Desk:\n{answer}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())