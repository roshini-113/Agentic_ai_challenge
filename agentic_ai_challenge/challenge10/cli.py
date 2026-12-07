import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import run_harnessed_agent
from .harness import HookManager, PermissionEngine, SandboxRunner, SessionLog, SkillLoader
from .tools import HarnessToolbox

load_dotenv(override=True)

CH10_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = CH10_DIR.parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = PACKAGE_DIR / "data"
OUT_DIR = PROJECT_ROOT / "outputs_challenge10"


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 10 - Governed Agent Harness")
    parser.add_argument("goal", nargs="?", default=None, help="Goal for a new session")
    parser.add_argument("--mode", choices=["read-only", "ask-on-write", "auto"], default="ask-on-write")
    parser.add_argument("--resume", dest="session_id", default=None, help="Resume an interrupted session ID")
    parser.add_argument("--max-steps", type=int, default=20)
    args = parser.parse_args()

    db_path = DATA_DIR / "orders.db"
    outbox_dir = PROJECT_ROOT / "outbox"

    sandbox = SandboxRunner(workspace_dir=OUT_DIR / "sandbox_workspace")
    skills = SkillLoader(skills_dir=CH10_DIR / "skills")
    toolbox = HarnessToolbox(
        db_path=db_path,
        catalog_path=DATA_DIR / "catalog.csv",
        outbox_dir=outbox_dir,
        sandbox=sandbox,
        skills=skills,
    )
    permissions = PermissionEngine(mode=args.mode)
    hooks = HookManager(
        audit_log_path=OUT_DIR / "audit.jsonl",
        db_path=db_path,
        outbox_dir=outbox_dir,
    )
    session = SessionLog(sessions_dir=OUT_DIR / "sessions", session_id=args.session_id)

    answer = run_harnessed_agent(
        goal=args.goal,
        agents_md_path=CH10_DIR / "AGENTS.md",
        toolbox=toolbox,
        permissions=permissions,
        hooks=hooks,
        session=session,
        max_steps=args.max_steps,
    )
    print(f"\nDesk:\n{answer}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())