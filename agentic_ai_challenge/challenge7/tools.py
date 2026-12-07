import csv
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field, ValidationError

from ..challenge5.retriever import HybridRetriever
from ..challenge6.safe_math import safe_calculate


# ---------------------------------------------------------------------------
# 1. Pydantic Argument Schemas
# ---------------------------------------------------------------------------

class QueryOrdersArgs(BaseModel):
    order_id: Optional[str] = Field(default=None, description="Exact order ID like 'MS-10422'.")
    customer: Optional[str] = Field(default=None, description="Customer or company name filter (e.g., 'Apex Industries').")
    min_delay_days: Optional[int] = Field(
        default=None,
        description="Filter for orders delayed by more than N days (e.g., 5)."
    )


class SearchCatalogArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Product keywords or SKU fragment.")


class CheckStockArgs(BaseModel):
    sku: str = Field(..., min_length=1, description="Exact product SKU (e.g., 'MS-VLV-0200').")


class CalculateArgs(BaseModel):
    expression: str = Field(..., min_length=1, description="Arithmetic expression using numbers and + - * / ( ).")


class SearchPoliciesArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Policy question or topic to retrieve.")


class DraftEmailArgs(BaseModel):
    to: str = Field(..., min_length=1, description="Recipient email address or customer contact name.")
    subject: str = Field(..., min_length=1, description="Email subject line.")
    body: str = Field(..., min_length=1, description="Complete email body including any cited policy clauses.")


class TodoListArgs(BaseModel):
    action: str = Field(..., description="'create' to set initial steps, 'complete' to mark a step done, 'view' to inspect.")
    tasks: Optional[list[str]] = Field(default=None, description="List of plan steps when action='create'.")
    task_index: Optional[int] = Field(default=None, description="0-based index of completed task when action='complete'.")


# ---------------------------------------------------------------------------
# 2. Agent Toolbox
# ---------------------------------------------------------------------------

class AgentToolbox:
    def __init__(
        self,
        db_path: Path,
        catalog_path: Path,
        retriever: HybridRetriever,
        outbox_dir: Path,
        enable_todo: bool = False,
    ):
        self.db_path = db_path
        self.catalog_path = catalog_path
        self.retriever = retriever
        self.outbox_dir = outbox_dir
        self.enable_todo = enable_todo
        self.todo_items: list[dict[str, Any]] = []

        self._validators: dict[str, type[BaseModel]] = {
            "query_orders": QueryOrdersArgs,
            "search_catalog": SearchCatalogArgs,
            "check_stock": CheckStockArgs,
            "calculate": CalculateArgs,
            "search_policies": SearchPoliciesArgs,
            "draft_email": DraftEmailArgs,
        }
        self._handlers: dict[str, Callable[[BaseModel], dict[str, Any]]] = {
            "query_orders": self._exec_query_orders,
            "search_catalog": self._exec_search_catalog,
            "check_stock": self._exec_check_stock,
            "calculate": self._exec_calculate,
            "search_policies": self._exec_search_policies,
            "draft_email": self._exec_draft_email,
        }

        if self.enable_todo:
            self._validators["manage_todo"] = TodoListArgs
            self._handlers["manage_todo"] = self._exec_manage_todo

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        schemas = [
            {
                "type": "function",
                "function": {
                    "name": "query_orders",
                    "description": (
                        "Search live orders in orders.db by exact order_id, customer name (e.g., 'Apex Industries'), "
                        "and/or minimum delay in days (e.g., min_delay_days=5). Returns matching orders and their line items."
                    ),
                    "parameters": QueryOrdersArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_stock",
                    "description": "Check current stock/inventory availability for an exact product SKU.",
                    "parameters": CheckStockArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_catalog",
                    "description": "Search catalog.csv by product name, description, or partial SKU.",
                    "parameters": SearchCatalogArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_policies",
                    "description": (
                        "Search Meridian's policy documents (delays, apologies/compensation, returns, shipping, bulk). "
                        "Returns cited passages with effective dates. Call multiple times with refined queries if needed."
                    ),
                    "parameters": SearchPoliciesArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Safely evaluate exact arithmetic expressions.",
                    "parameters": CalculateArgs.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "draft_email",
                    "description": (
                        "Save a customer email draft into the local outbox/ folder (does NOT send external emails). "
                        "Use this whenever asked to draft or prepare an email."
                    ),
                    "parameters": DraftEmailArgs.model_json_schema(),
                },
            },
        ]

        if self.enable_todo:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "manage_todo",
                        "description": (
                            "Maintain a step-by-step execution checklist. Call action='create' on your very first step "
                            "to outline your plan before running other tools, and action='complete' as you finish steps."
                        ),
                        "parameters": TodoListArgs.model_json_schema(),
                    },
                }
            )

        return schemas

    def execute(self, tool_name: str, raw_args: Any) -> dict[str, Any]:
        if tool_name not in self._validators:
            return {"ok": False, "error": f"Unknown tool '{tool_name}'."}
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            validated = self._validators[tool_name].model_validate(parsed)
            return self._handlers[tool_name](validated)
        except ValidationError as ve:
            return {"ok": False, "error": f"Invalid arguments: {ve.errors()}"}
        except Exception as exc:
            return {"ok": False, "error": f"Execution error: {exc}"}

    # -----------------------------------------------------------------------
    # Tool Implementations
    # -----------------------------------------------------------------------

    def _exec_query_orders(self, args: QueryOrdersArgs) -> dict[str, Any]:
        if not self.db_path.exists():
            return {"ok": False, "error": f"orders.db not found at {self.db_path}"}

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            tables = [
                r["name"]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            ]
            main_table = "orders" if "orders" in tables else tables[0]
            rows = [dict(r) for r in conn.execute(f"SELECT * FROM {main_table}").fetchall()]

            # Attach items table if present
            items_table = next((t for t in tables if "item" in t.lower()), None)
            items_by_order: dict[str, list[dict[str, Any]]] = {}
            if items_table:
                item_rows = [dict(r) for r in conn.execute(f"SELECT * FROM {items_table}").fetchall()]
                for ir in item_rows:
                    fk = next((v for k, v in ir.items() if "order" in k.lower() and v is not None), None)
                    if fk:
                        items_by_order.setdefault(str(fk).upper(), []).append(ir)

        filtered: list[dict[str, Any]] = []
        for row in rows:
            oid_val = next((str(v) for k, v in row.items() if "order" in k.lower() and "id" in k.lower()), "")
            if not oid_val:
                oid_val = str(next(iter(row.values())))

            if args.order_id and oid_val.upper() != args.order_id.strip().upper():
                continue

            if args.customer:
                cust_blob = " ".join(str(v) for k, v in row.items() if "cust" in k.lower() or "comp" in k.lower() or "name" in k.lower())
                if not cust_blob:
                    cust_blob = " ".join(str(v) for v in row.values())
                if args.customer.strip().lower() not in cust_blob.lower():
                    continue

            if args.min_delay_days is not None:
                delay_val = None
                for k, v in row.items():
                    if "delay" in k.lower() and v is not None:
                        try:
                            delay_val = float(v)
                        except ValueError:
                            pass
                # Fallback if delay is stored in status text like "Delayed (7 days)"
                if delay_val is None:
                    m = re.search(r"delay\w*\D+(\d+)", " ".join(str(v) for v in row.values()), re.IGNORECASE)
                    if m:
                        delay_val = float(m.group(1))
                if delay_val is None or delay_val <= args.min_delay_days:
                    continue

            enriched = dict(row)
            if oid_val.upper() in items_by_order:
                enriched["items"] = items_by_order[oid_val.upper()]
            filtered.append(enriched)

        return {"ok": True, "count": len(filtered), "orders": filtered[:15]}

    def _exec_check_stock(self, args: CheckStockArgs) -> dict[str, Any]:
        if not self.catalog_path.exists():
            return {"ok": False, "error": "catalog.csv not found."}
        target = args.sku.strip().upper()
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sku_key = next((k for k in row.keys() if "sku" in k.lower()), None)
                if sku_key and row[sku_key].strip().upper() == target:
                    return {"ok": True, "sku": row[sku_key], "record": dict(row)}
        return {"ok": False, "error": f"SKU '{args.sku}' not found in catalog.csv."}

    def _exec_search_catalog(self, args: SearchCatalogArgs) -> dict[str, Any]:
        if not self.catalog_path.exists():
            return {"ok": False, "error": "catalog.csv not found."}
        terms = [t.lower() for t in args.query.split() if t.strip()]
        matches = []
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                blob = " ".join(str(v) for v in row.values()).lower()
                if all(t in blob for t in terms):
                    matches.append(dict(row))
        return {"ok": True, "count": len(matches), "results": matches[:10]}

    def _exec_search_policies(self, args: SearchPoliciesArgs) -> dict[str, Any]:
        if not self.retriever.records:
            return {"ok": False, "error": "Policy index is empty."}
        hits = self.retriever.search(query=args.query, top_k=4, use_hybrid=True, use_rerank=False)
        return {
            "ok": True,
            "query": args.query,
            "passages": [
                {
                    "citation": h["citation"],
                    "effective_date": h["effective_date"],
                    "section": h["section"],
                    "text": h["text"],
                }
                for h in hits
            ],
        }

    def _exec_calculate(self, args: CalculateArgs) -> dict[str, Any]:
        return safe_calculate(args.expression)

    def _exec_draft_email(self, args: DraftEmailArgs) -> dict[str, Any]:
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        safe_recipient = re.sub(r"[^A-Za-z0-9_-]+", "_", args.to)[:30]
        file_path = self.outbox_dir / f"draft_{ts}_{safe_recipient}.txt"

        content = (
            f"TO: {args.to}\n"
            f"SUBJECT: {args.subject}\n"
            f"CREATED_UTC: {datetime.now(timezone.utc).isoformat()}\n"
            f"{'-' * 60}\n\n"
            f"{args.body}\n"
        )
        file_path.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "status": "saved_to_outbox",
            "file_path": str(file_path),
            "to": args.to,
            "subject": args.subject,
        }

    def _exec_manage_todo(self, args: TodoListArgs) -> dict[str, Any]:
        act = args.action.strip().lower()
        if act == "create" and args.tasks:
            self.todo_items = [{"step": i, "task": t, "done": False} for i, t in enumerate(args.tasks)]
            return {"ok": True, "plan": self.todo_items}
        if act == "complete" and args.task_index is not None:
            if 0 <= args.task_index < len(self.todo_items):
                self.todo_items[args.task_index]["done"] = True
                return {"ok": True, "plan": self.todo_items}
            return {"ok": False, "error": f"Invalid task_index {args.task_index}"}
        return {"ok": True, "plan": self.todo_items}