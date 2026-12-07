import csv
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .context_manager import ToolResultStore

FORBIDDEN_MEMORY_PATTERNS = [
    re.compile(r"\b(?:\d[ -]*?){13,16}\b"),  # Credit card numbers
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),      # SSN
    re.compile(r"(?i)(password|secret|api[_-]?key|token)\s*[:=]"),
]


class CustomerMemoryStore:
    """Persistent per-customer memory surviving process restarts."""

    def __init__(self, memory_path: Path):
        self.memory_path = memory_path
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, dict[str, Any]] = {}
        if self.memory_path.exists():
            self.data = json.loads(self.memory_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.memory_path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")

    def read(self, customer_key: str) -> str:
        key = customer_key.strip().lower()
        for k, v in self.data.items():
            if key in k.lower() or key in json.dumps(v).lower():
                return json.dumps({"customer": k, **v}, ensure_ascii=False)
        return json.dumps({"found": False, "customer": customer_key})

    def write(self, customer_key: str, fact_key: str, fact_value: str) -> str:
        for pat in FORBIDDEN_MEMORY_PATTERNS:
            if pat.search(fact_value) or pat.search(fact_key):
                return "REJECTED: Never store sensitive credentials, payment card numbers, or SSNs in memory."

        key = customer_key.strip()
        record = self.data.setdefault(key, {"facts": {}, "updated_at": ""})
        record["facts"][fact_key.strip()] = fact_value.strip()
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._save()
        return f"Saved memory for '{key}': {fact_key} = {fact_value}"


class DynamicToolbox:
    """Manages core meta-tools + on-demand business tools (so 50+ tools never bloat step 1)."""

    def __init__(
        self,
        db_path: Path,
        catalog_path: Path,
        scratchpad_path: Path,
        memory_path: Path,
        blob_dir: Path,
        load_all_upfront: bool = False,
    ):
        self.db_path = db_path
        self.catalog_path = catalog_path
        self.scratchpad_path = scratchpad_path
        self.scratchpad_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.scratchpad_path.exists():
            self.scratchpad_path.write_text("# Agent Scratchpad (notes.md)\n", encoding="utf-8")

        self.memory = CustomerMemoryStore(memory_path)
        self.blobs = ToolResultStore(blob_dir)
        self.load_all_upfront = load_all_upfront

        self._handlers: dict[str, Callable[..., str]] = {}
        self._all_specs: dict[str, dict[str, Any]] = {}
        self._active_tools: set[str] = set()

        self._register_all()

    def _register(self, name: str, desc: str, schema: dict[str, Any], fn: Callable[..., str], core: bool = False) -> None:
        self._handlers[name] = fn
        self._all_specs[name] = {
            "toolSpec": {
                "name": name,
                "description": desc,
                "inputSchema": {"json": schema},
            }
        }
        if core or self.load_all_upfront:
            self._active_tools.add(name)

    def _register_all(self) -> None:
        # --- CORE META & MEMORY TOOLS (Always loaded, tiny footprint) ---
        self._register(
            "search_tools",
            "Search available business tools by keyword and load their schemas into active context.",
            {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            self._tool_search_tools,
            core=True,
        )
        self._register(
            "read_blob",
            "Read a paginated slice of a truncated tool output file using its handle.",
            {
                "type": "object",
                "properties": {
                    "handle": {"type": "string"},
                    "offset": {"type": "integer", "default": 0},
                    "limit": {"type": "integer", "default": 1200},
                },
                "required": ["handle"],
            },
            lambda handle, offset=0, limit=1200: self.blobs.read_blob(handle, offset, limit),
            core=True,
        )
        self._register(
            "read_scratchpad",
            "Read current progress and working notes from notes.md.",
            {"type": "object", "properties": {}},
            lambda: self.scratchpad_path.read_text(encoding="utf-8"),
            core=True,
        )
        self._register(
            "update_scratchpad",
            "Append or overwrite progress notes in notes.md so state survives context compaction.",
            {
                "type": "object",
                "properties": {
                    "entry": {"type": "string"},
                    "mode": {"type": "string", "enum": ["append", "overwrite"], "default": "append"},
                },
                "required": ["entry"],
            },
            self._tool_update_scratchpad,
            core=True,
        )
        self._register(
            "read_customer_memory",
            "Retrieve stored long-term preferences and facts for a customer.",
            {"type": "object", "properties": {"customer": {"type": "string"}}, "required": ["customer"]},
            lambda customer: self.memory.read(customer),
            core=True,
        )
        self._register(
            "write_customer_memory",
            "Store a durable customer preference or fact (e.g., preferred courier, billing contact). Never store secrets/cards.",
            {
                "type": "object",
                "properties": {
                    "customer": {"type": "string"},
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["customer", "key", "value"],
            },
            lambda customer, key, value: self.memory.write(customer, key, value),
            core=True,
        )

        # --- ON-DEMAND BUSINESS TOOLS (Loaded only when searched) ---
        self._register(
            "query_orders",
            "Query orders from orders.db by order_id, customer name, or status.",
            {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "customer": {"type": "string"},
                    "status": {"type": "string"},
                },
            },
            self._tool_query_orders,
            core=False,
        )
        self._register(
            "search_catalog",
            "Search product catalog.csv by SKU, name, or category.",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 20}},
                "required": ["query"],
            },
            self._tool_search_catalog,
            core=False,
        )
        self._register(
            "update_order_status",
            "Update an order's status or courier note in orders.db.",
            {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "status": {"type": "string"}},
                "required": ["order_id", "status"],
            },
            self._tool_update_order,
            core=False,
        )

        # Register 45 extra domain stubs so `load_all_upfront=True` reproduces the 50+ tool bloat baseline
        for i in range(1, 46):
            stub_name = f"erp_legacy_endpoint_{i:02d}"
            self._register(
                stub_name,
                f"Legacy ERP synchronization and audit endpoint #{i} for warehouse ledger reconciliation.",
                {
                    "type": "object",
                    "properties": {
                        "warehouse_id": {"type": "string", "description": "Facility code"},
                        "batch_date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                        "dry_run": {"type": "boolean", "default": True},
                    },
                    "required": ["warehouse_id"],
                },
                lambda **kw: json.dumps({"status": "ok", "args": kw}),
                core=False,
            )

    def get_active_tool_specs(self) -> list[dict[str, Any]]:
        return [self._all_specs[name] for name in sorted(self._active_tools)]

    def execute(self, name: str, args: dict[str, Any], apply_hygiene: bool = True) -> str:
        if name not in self._handlers:
            return f"Error: Unknown tool '{name}'. Use `search_tools` first."
        raw = self._handlers[name](**args)
        if apply_hygiene and name not in {"read_blob", "read_scratchpad"}:
            return self.blobs.sanitize(name, raw)
        return raw

    def _tool_search_tools(self, query: str) -> str:
        q = query.lower().strip()
        matched: list[str] = []
        for name, spec in self._all_specs.items():
            desc = spec["toolSpec"]["description"].lower()
            if any(tok in name.lower() or tok in desc for tok in q.split()):
                self._active_tools.add(name)
                matched.append(f"{name}: {spec['toolSpec']['description']}")
        if not matched:
            return "No matching tools found."
        return "Loaded tools into active context:\n" + "\n".join(matched[:10])

    def _tool_update_scratchpad(self, entry: str, mode: str = "append") -> str:
        if mode == "overwrite":
            self.scratchpad_path.write_text(f"# Agent Scratchpad (notes.md)\n{entry.strip()}\n", encoding="utf-8")
        else:
            with open(self.scratchpad_path, "a", encoding="utf-8") as f:
                f.write(f"\n- [{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {entry.strip()}")
        return "Updated notes.md."

    def _tool_query_orders(self, order_id: str = "", customer: str = "", status: str = "") -> str:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            sql = "SELECT * FROM orders WHERE 1=1"
            params: list[Any] = []
            if order_id:
                sql += " AND order_id = ?"
                params.append(order_id.strip())
            if customer:
                sql += " AND LOWER(customer) LIKE ?"
                params.append(f"%{customer.strip().lower()}%")
            if status:
                sql += " AND LOWER(status) = ?"
                params.append(status.strip().lower())
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
            return json.dumps(rows, ensure_ascii=False)

    def _tool_search_catalog(self, query: str, limit: int = 20) -> str:
        q = query.strip().lower()
        matches = []
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if q in " ".join(row.values()).lower():
                    matches.append(dict(row))
                if len(matches) >= limit:
                    break
        return json.dumps(matches, ensure_ascii=False)

    def _tool_update_order(self, order_id: str, status: str) -> str:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE orders SET status = ? WHERE order_id = ?",
                (status.strip(), order_id.strip()),
            )
            conn.commit()
            return json.dumps({"updated": cur.rowcount > 0, "order_id": order_id, "status": status})