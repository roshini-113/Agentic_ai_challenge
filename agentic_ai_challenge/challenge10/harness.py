import json
import re
import sqlite3
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


# =====================================================================
# 1. PERMISSIONS ENGINE (allow / ask / deny + argument rules + modes)
# =====================================================================
@dataclass
class PermissionDecision:
    action: str  # "allow" | "ask" | "deny"
    reason: str


class PermissionEngine:
    WRITE_TOOLS = {"cancel_order", "refund_order", "draft_email", "delete_test_orders", "run_sandbox_python"}

    def __init__(self, mode: str = "ask-on-write"):
        if mode not in {"read-only", "ask-on-write", "auto"}:
            raise ValueError(f"Invalid mode: {mode}")
        self.mode = mode

    def evaluate(self, tool_name: str, args: dict[str, Any]) -> PermissionDecision:
        # Hard argument-level and tool-level policies (apply in ALL modes)
        if tool_name == "delete_test_orders":
            return PermissionDecision("deny", "Bulk deletion ('delete_test_orders') is strictly prohibited by policy.")

        if tool_name == "refund_order":
            amount = float(args.get("amount", 0))
            if amount > 10000:
                return PermissionDecision("deny", f"Refund of ₹{amount:,.2f} exceeds ₹10,000 hard limit.")
            if amount > 5000:
                return PermissionDecision("ask", f"Refund of ₹{amount:,.2f} exceeds ₹5,000 and requires manager approval.")

        if tool_name == "cancel_order":
            return PermissionDecision("ask", f"Cancelling order {args.get('order_id')} requires explicit confirmation.")

        # Mode-level rules
        is_write = tool_name in self.WRITE_TOOLS
        if self.mode == "read-only" and is_write:
            return PermissionDecision("deny", f"Mode is 'read-only': write tool '{tool_name}' is blocked.")

        if self.mode == "ask-on-write" and is_write:
            return PermissionDecision("ask", f"Mode is 'ask-on-write': approve execution of '{tool_name}'?")

        return PermissionDecision("allow", "Permitted by policy.")

    def enforce(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str]:
        decision = self.evaluate(tool_name, args)
        if decision.action == "allow":
            return True, decision.reason
        if decision.action == "deny":
            return False, f"PERMISSION DENIED: {decision.reason}"

        # Interactive terminal approval gate for "ask"
        print(f"\n[PERMISSION GATE] Tool: {tool_name} | Args: {json.dumps(args)}")
        print(f"Reason: {decision.reason}")
        ans = input("Approve action? [y/N]: ").strip().lower()
        if ans in {"y", "yes"}:
            return True, "Approved by human operator."
        return False, f"PERMISSION DENIED BY USER: {decision.reason}"


# =====================================================================
# 2. HOOKS MANAGER (pre_tool, post_tool, on_stop verify-before-finish)
# =====================================================================
class HookManager:
    def __init__(self, audit_log_path: Path, db_path: Path, outbox_dir: Path):
        self.audit_log_path = audit_log_path
        self.db_path = db_path
        self.outbox_dir = outbox_dir
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.pre_hooks: list[Callable[[str, dict[str, Any]], tuple[bool, dict[str, Any], str]]] = []
        self.post_hooks: list[Callable[[str, dict[str, Any], str], None]] = [self._audit_hook]
        self.stop_hooks: list[Callable[[str], tuple[bool, str]]] = [self._verify_email_orders_on_stop]

    def _audit_hook(self, tool_name: str, args: dict[str, Any], output: str) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
            "arguments": args,
            "output_preview": output[:300],
        }
        with open(self.audit_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _verify_email_orders_on_stop(self, final_answer: str) -> tuple[bool, str]:
        """On-stop hook: verify any ORD-XXXX mentioned in outbox drafts exists in orders.db."""
        if not self.outbox_dir.exists():
            return True, "OK"

        referenced_ids: set[str] = set()
        for draft in self.outbox_dir.glob("*.txt"):
            text = draft.read_text(encoding="utf-8")
            referenced_ids.update(re.findall(r"\bORD-\d+\b", text.upper()))

        if not referenced_ids:
            return True, "OK"

        with sqlite3.connect(self.db_path) as conn:
            existing = {
                row[0].upper()
                for row in conn.execute("SELECT order_id FROM orders").fetchall()
            }

        missing = sorted(referenced_ids - existing)
        if missing:
            return (
                False,
                f"ON-STOP VERIFICATION FAILED: Outbox draft references non-existent order IDs {missing}. "
                "Verify real order IDs with `query_orders` and fix the draft before stopping.",
            )
        return True, "All referenced orders verified."

    def run_pre(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
        cur_args = dict(args)
        for hook in self.pre_hooks:
            ok, cur_args, msg = hook(tool_name, cur_args)
            if not ok:
                return False, cur_args, msg
        return True, cur_args, "OK"

    def run_post(self, tool_name: str, args: dict[str, Any], output: str) -> None:
        for hook in self.post_hooks:
            hook(tool_name, args, output)

    def run_on_stop(self, final_answer: str) -> tuple[bool, str]:
        for hook in self.stop_hooks:
            ok, reason = hook(final_answer)
            if not ok:
                return False, reason
        return True, "OK"


# =====================================================================
# 3. ISOLATED SANDBOX RUNNER (No network, single mounted workspace)
# =====================================================================
class SandboxRunner:
    def __init__(self, workspace_dir: Path, image: str = "python:3.12-slim"):
        self.workspace_dir = workspace_dir.resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.image = image

    def run_python(self, code: str, timeout_sec: int = 15) -> str:
        script_path = self.workspace_dir / "_sandbox_task.py"
        script_path.write_text(code, encoding="utf-8")

        cmd = [
            "docker",
            "run",
            "--rm",
            "--network", "none",                 # No internet/LAN access
            "--read-only",                       # Immutable root filesystem
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--memory", "256m",
            "--cpus", "1.0",
            "-v", f"{self.workspace_dir}:/workspace:rw",
            "-w", "/workspace",
            self.image,
            "python", "/workspace/_sandbox_task.py",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            out = (proc.stdout or "") + (f"\nSTDERR:\n{proc.stderr}" if proc.stderr else "")
            return f"[exit_code={proc.returncode}]\n{out.strip()}"
        except FileNotFoundError:
            return "Sandbox Error: Docker CLI not found. Install/start Docker Desktop to execute sandboxed code."
        except subprocess.TimeoutExpired:
            return f"Sandbox Error: Execution timed out after {timeout_sec}s."


# =====================================================================
# 4. FOLDER-BASED SKILLS LOADER (SKILL.md progressive disclosure)
# =====================================================================
class SkillLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir

    def list_summaries(self) -> list[dict[str, str]]:
        if not self.skills_dir.exists():
            return []
        summaries: list[dict[str, str]] = []
        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            raw = skill_md.read_text(encoding="utf-8")
            name = skill_md.parent.name
            desc = "No description provided."
            m_name = re.search(r"^name:\s*(.+)$", raw, re.MULTILINE)
            m_desc = re.search(r"^description:\s*(.+)$", raw, re.MULTILINE)
            if m_name:
                name = m_name.group(1).strip()
            if m_desc:
                desc = m_desc.group(1).strip()
            summaries.append({"name": name, "description": desc})
        return summaries

    def load_skill(self, skill_name: str) -> str:
        safe_name = Path(skill_name).name
        skill_md = (self.skills_dir / safe_name / "SKILL.md").resolve()
        if not skill_md.exists() or skill_md.parent.parent != self.skills_dir.resolve():
            return f"Skill '{skill_name}' not found."
        return skill_md.read_text(encoding="utf-8")


# =====================================================================
# 5. CRASH-RESILIENT JSONL SESSION LOG (--resume <id>)
# =====================================================================
class SessionLog:
    def __init__(self, sessions_dir: Path, session_id: str | None = None):
        self.sessions_dir = sessions_dir
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        self.log_path = self.sessions_dir / f"{self.session_id}.jsonl"

    def append_message(self, message: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "message",
            "message": message,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_messages(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        messages: list[dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "message":
                messages.append(rec["message"])

        # If process crashed after an assistant toolUse before toolResult was written,
        # trim the dangling toolUse turn so Bedrock Converse resumes cleanly.
        if messages and messages[-1]["role"] == "assistant":
            if any("toolUse" in b for b in messages[-1].get("content", [])):
                messages.pop()
        return messagesx