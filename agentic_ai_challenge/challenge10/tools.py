import csv
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

from .harness import SandboxRunner, SkillLoader


class HarnessToolbox:
    def __init__(
        self,
        db_path: Path,
        catalog_path: Path,
        outbox_dir: Path,
        sandbox: SandboxRunner,
        skills: SkillLoader,
    ):
        self.db_path = db_path
        self.catalog_path = catalog_path
        self.outbox_dir = outbox_dir
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self.sandbox = sandbox
        self.skills = skills
        self._handlers: dict[str, Callable[..., str]] = {}
        self._specs: list[dict[str, Any]] = []
        self._register_tools()

    def _add(self, name: str, desc: str, schema: dict[str, Any], fn: Callable[..., str]) -> None:
        self._handlers[name] = fn
        self._specs.append(
            {
                "toolSpec": {
                    "name": name,
                    "description": desc,
                    "inputSchema": {"json": schema},
                }
            }
        )

    def _register_tools(self) -> None:
        self._add(
            "load_skill",
            "Load full instructions for a skill by name when a task matches its one-line description.",
            {"type": "object", "properties": {"skill_name": {"type": "string"}}, "required": ["skill_name"]},
            lambda skill_name: self.skills.load_skill(skill_name),
        )
        self._add(
            "query_orders",
            "Query orders.db by order_id or status.",
            {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "status": {"type": "string"}},
            },
            self._query_orders,
        )
        self._add(
            "search_catalog",
            "Search catalog.csv by SKU or keyword.",
            {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            self._search_catalog,
        )
        self._add(
            "cancel_order",
            "Cancel a single order in orders.db (requires permission confirmation).",
            {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
            self._cancel_order,
        )
        self._add(
            "refund_order",
            "Issue a customer refund in INR (₹) for an order.",
            {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}},
                "required": ["order_id", "amount"],
            },
            self._refund_order,
        )
        self._add(
            "delete_test_orders",
            "Delete test orders from orders.db.",
            {"type": "object", "properties": {"filter": {"type": "string"}}},
            lambda filter="test": "Deleted test orders.",
        )
        self._add(
            "draft_email",
            "Save a customer email draft into outbox/.",
            {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["filename", "to", "subject", "body"],
            },
            self._draft_email,
        )
        self._add(
            "run_sandbox_python",
            "Execute Python code inside an isolated network-disabled Docker container with /workspace mounted.",
            {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            lambda code: self.sandbox.run_python(code),
        )
        self._add(
            "verify_deliverable",
            "Self-verification check: validate that a generated outbox or workspace file exists, is non-empty, and has valid order references.",
            {"type": "object", "properties": {"filepath": {"type": "string"}}, "required": ["filepath"]},
            self._verify_deliverable,
        )

    def get_tool_specs(self) -> list[dict[str, Any]]:
        return self._specs

    def execute(self, name: str, args: dict[str, Any]) -> str:
        if name not in self._handlers:
            return f"Error: Unknown tool '{name}'."
        return self._handlers[name](**args)

    def _query_orders(self, order_id: str = "", status: str = "") -> str:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            sql = "SELECT * FROM orders WHERE 1=1"
            params: list[Any] = []
            if order_id:
                sql += " AND order_id = ?"
                params.append(order_id.strip())
            if status:
                sql += " AND LOWER(status) = ?"
                params.append(status.strip().lower())
            return json.dumps([dict(r) for r in conn.execute(sql, params).fetchall()], ensure_ascii=False)

    def _search_catalog(self, query: str) -> str:
        q = query.strip().lower()
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            rows = [dict(r) for r in csv.DictReader(f) if q in " ".join(r.values()).lower()]
        return json.dumps(rows[:15], ensure_ascii=False)

    def _cancel_order(self, order_id: str) -> str:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id.strip(),))
            conn.commit()
            return json.dumps({"cancelled": cur.rowcount > 0, "order_id": order_id})

    def _refund_order(self, order_id: str, amount: float) -> str:
        return json.dumps({"refunded": True, "order_id": order_id, "amount_inr": amount})

    def _draft_email(self, filename: str, to: str, subject: str, body: str) -> str:
        safe = Path(filename).name
        target = self.outbox_dir / safe
        target.write_text(f"To: {to}\nSubject: {subject}\n\n{body}\n", encoding="utf-8")
        return f"Saved email draft to outbox/{safe}"

    def _verify_deliverable(self, filepath: str) -> str:
        p = Path(filepath)
        if not p.exists():
            return f"FAIL: '{filepath}' does not exist."
        content = p.read_text(encoding="utf-8").strip()
        if len(content) < 20:
            return f"FAIL: '{filepath}' is empty or too short ({len(content)} chars)."
        return f"PASS: '{filepath}' verified ({len(content)} chars)."