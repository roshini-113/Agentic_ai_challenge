import csv
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field, ValidationError

from ..challenge5.retriever import HybridRetriever
from .safe_math import safe_calculate


# ---------------------------------------------------------------------------
# 1. Pydantic Argument Validators
# ---------------------------------------------------------------------------

class GetOrderArgs(BaseModel):
    order_id: str = Field(..., min_length=1, description="Order identifier such as MS-10422.")


class SearchCatalogArgs(BaseModel):
    query: str = Field(default="", description="Keywords, product name, or SKU fragment.")
    filters: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional exact/numeric filters such as {'category': 'Valves', 'max_price': 2500}."
    )


class CheckStockArgs(BaseModel):
    sku: str = Field(..., min_length=1, description="Exact product SKU such as MS-VLV-0200.")


class CalculateArgs(BaseModel):
    expression: str = Field(
        ...,
        min_length=1,
        description="Pure arithmetic expression using numbers and + - * / ( ), e.g. '340 * 1875 * (1 - 0.12)'."
    )


class SearchPoliciesArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Standalone policy question or topic.")


# ---------------------------------------------------------------------------
# 2. Tool Registry & Execution
# ---------------------------------------------------------------------------

class MeridianToolbox:
    def __init__(
        self,
        db_path: Path,
        catalog_path: Path,
        retriever: HybridRetriever,
        vague_mode: bool = False,
    ):
        self.db_path = db_path
        self.catalog_path = catalog_path
        self.retriever = retriever
        self.vague_mode = vague_mode

        self._validators: dict[str, type[BaseModel]] = {
            "get_order": GetOrderArgs,
            "search_catalog": SearchCatalogArgs,
            "check_stock": CheckStockArgs,
            "calculate": CalculateArgs,
            "search_policies": SearchPoliciesArgs,
        }

        self._handlers: dict[str, Callable[[BaseModel], dict[str, Any]]] = {
            "get_order": self._exec_get_order,
            "search_catalog": self._exec_search_catalog,
            "check_stock": self._exec_check_stock,
            "calculate": self._exec_calculate,
            "search_policies": self._exec_search_policies,
        }

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Return Ollama JSON-schema tool definitions (clear teammate docs vs. deliberately vague for Stretch)."""
        if self.vague_mode:
            # STRETCH: Deliberately vague descriptions to observe tool-routing degradation
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "get_order",
                        "description": "Gets info.",
                        "parameters": GetOrderArgs.model_json_schema(),
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search_catalog",
                        "description": "Searches stuff.",
                        "parameters": SearchCatalogArgs.model_json_schema(),
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "check_stock",
                        "description": "Checks numbers.",
                        "parameters": CheckStockArgs.model_json_schema(),
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "description": "Does math.",
                        "parameters": CalculateArgs.model_json_schema(),
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search_policies",
                        "description": "Looks up text.",
                        "parameters": SearchPoliciesArgs.model_json_schema(),
                    },
                },
            ]

        return [
            {
                "type": "function",
                "function": {
                    "name": "get_order",
                    "description": (
                        "Look up live customer order status, customer name, line items, order date, "
                        "and shipping details from the SQLite orders database using an exact order_id "
                        "(e.g., 'MS-10422'). Use this whenever a user asks where an order is or asks "
                        "about a specific order ID."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {
                                "type": "string",
                                "description": "Exact order ID (e.g., 'MS-10422').",
                            }
                        },
                        "required": ["order_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_catalog",
                    "description": (
                        "Search Meridian's product catalog (catalog.csv) by product name, description, "
                        "category, or SKU, with optional attribute/price filters (e.g., {'category': 'Valves', "
                        "'max_price': 3000}). Use this to find SKUs, unit prices, specs, or matching items."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Product search terms (e.g., '2-inch brass valve').",
                            },
                            "filters": {
                                "type": "object",
                                "description": "Optional key-value filters such as category, material, max_price, min_price.",
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_stock",
                    "description": (
                        "Check current available inventory quantity and stock status for a single exact "
                        "product SKU (e.g., 'MS-VLV-0200'). If you only have a product name, call "
                        "search_catalog first to get the SKU."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sku": {
                                "type": "string",
                                "description": "Exact product SKU code (e.g., 'MS-VLV-0200').",
                            }
                        },
                        "required": ["sku"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": (
                        "Evaluate an exact arithmetic expression using a deterministic calculator. "
                        "ALWAYS use this tool for totals, percentages, bulk discounts, taxes, or unit math "
                        "instead of estimating in your head. Example: '340 * 1875 * 0.12'."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "Mathematical expression using numbers and + - * / ( ).",
                            }
                        },
                        "required": ["expression"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_policies",
                    "description": (
                        "Search Meridian's official company policy documents (returns, shipping, delays, "
                        "bulk discounts, warranties) using hybrid RAG retrieval. Returns cited policy "
                        "passages with effective dates. Use this for any policy or terms question."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Standalone search query describing the policy topic.",
                            }
                        },
                        "required": ["query"],
                    },
                },
            },
        ]

    def execute(self, tool_name: str, raw_args: Any) -> dict[str, Any]:
        """Validate arguments and run the requested tool; always return a structured dict."""
        if tool_name not in self._validators:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"Unknown tool '{tool_name}'. Available tools: {list(self._validators.keys())}",
            }

        try:
            if isinstance(raw_args, str):
                parsed_dict = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, dict):
                parsed_dict = raw_args
            else:
                return {"ok": False, "tool": tool_name, "error": "Arguments must be a JSON object."}

            validated_args = self._validators[tool_name].model_validate(parsed_dict)
            return self._handlers[tool_name](validated_args)

        except ValidationError as ve:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"Argument validation failed: {ve.errors()}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"Tool execution error: {exc}",
            }

    # -----------------------------------------------------------------------
    # Individual Tool Implementations
    # -----------------------------------------------------------------------

    def _exec_get_order(self, args: GetOrderArgs) -> dict[str, Any]:
        if not self.db_path.exists():
            return {"ok": False, "error": f"Database not found at {self.db_path}"}

        target_id = args.order_id.strip().upper()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            tables = [
                r["name"]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            ]
            if not tables:
                return {"ok": False, "error": "No tables found in orders.db"}

            main_table = "orders" if "orders" in tables else tables[0]
            cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({main_table})").fetchall()]
            id_col = next((c for c in cols if "order" in c.lower() and "id" in c.lower()), cols[0])

            row = conn.execute(
                f"SELECT * FROM {main_table} WHERE UPPER({id_col}) = ?",
                (target_id,),
            ).fetchone()

            if not row:
                return {
                    "ok": False,
                    "order_id": args.order_id,
                    "error": f"Order '{args.order_id}' was not found in the database.",
                }

            order_data = dict(row)

            # Attach line items if a separate order_items table exists
            items_table = next((t for t in tables if "item" in t.lower()), None)
            if items_table:
                item_cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({items_table})").fetchall()]
                fk_col = next((c for c in item_cols if "order" in c.lower()), None)
                if fk_col:
                    item_rows = conn.execute(
                        f"SELECT * FROM {items_table} WHERE UPPER({fk_col}) = ?",
                        (target_id,),
                    ).fetchall()
                    order_data["items"] = [dict(ir) for ir in item_rows]

            return {"ok": True, "order": order_data}

    def _load_catalog_rows(self) -> list[dict[str, str]]:
        if not self.catalog_path.exists():
            return []
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _exec_search_catalog(self, args: SearchCatalogArgs) -> dict[str, Any]:
        rows = self._load_catalog_rows()
        if not rows:
            return {"ok": False, "error": f"Catalog not found or empty at {self.catalog_path}"}

        q_terms = [t.lower() for t in args.query.split() if t.strip()]
        filters = args.filters or {}
        matches: list[dict[str, Any]] = []

        for row in rows:
            blob = " ".join(str(v) for v in row.values()).lower()
            if q_terms and not all(term in blob for term in q_terms):
                continue

            # Apply optional filters
            skip = False
            price_key = next((k for k in row.keys() if "price" in k.lower()), None)
            price_val = None
            if price_key and row.get(price_key):
                try:
                    price_val = float(str(row[price_key]).replace(",", "").replace("₹", "").replace("$", ""))
                except ValueError:
                    price_val = None

            for fk, fv in filters.items():
                fk_low = fk.lower()
                if fk_low == "max_price" and price_val is not None and price_val > float(fv):
                    skip = True
                elif fk_low == "min_price" and price_val is not None and price_val < float(fv):
                    skip = True
                else:
                    col_match = next((k for k in row.keys() if k.lower() == fk_low), None)
                    if col_match and str(fv).lower() not in str(row[col_match]).lower():
                        skip = True
            if skip:
                continue

            matches.append(dict(row))

        return {
            "ok": True,
            "query": args.query,
            "filters": filters,
            "count": len(matches),
            "results": matches[:10],
        }

    def _exec_check_stock(self, args: CheckStockArgs) -> dict[str, Any]:
        rows = self._load_catalog_rows()
        if not rows:
            return {"ok": False, "error": f"Catalog not found at {self.catalog_path}"}

        target_sku = args.sku.strip().upper()
        for row in rows:
            sku_key = next((k for k in row.keys() if "sku" in k.lower()), None)
            if sku_key and row[sku_key].strip().upper() == target_sku:
                stock_key = next(
                    (k for k in row.keys() if any(w in k.lower() for w in ("stock", "qty", "quantity", "avail", "status"))),
                    None,
                )
                return {
                    "ok": True,
                    "sku": row[sku_key],
                    "name": row.get("name") or row.get("description") or row.get("product_name", ""),
                    "stock_field": stock_key,
                    "stock_value": row.get(stock_key) if stock_key else "Not tracked in catalog",
                    "full_record": dict(row),
                }

        return {
            "ok": False,
            "sku": args.sku,
            "error": f"SKU '{args.sku}' does not exist in catalog.csv.",
        }

    def _exec_calculate(self, args: CalculateArgs) -> dict[str, Any]:
        res = safe_calculate(args.expression)
        if not res["ok"]:
            return {"ok": False, "error": res["error"]}
        return res

    def _exec_search_policies(self, args: SearchPoliciesArgs) -> dict[str, Any]:
        if not self.retriever.records:
            return {
                "ok": False,
                "error": "Policy index is empty. Run Challenge 5 ingest first.",
            }
        hits = self.retriever.search(query=args.query, top_k=4, use_hybrid=True, use_rerank=False)
        formatted = [
            {
                "citation": h["citation"],
                "effective_date": h["effective_date"],
                "section": h["section"],
                "text": h["text"],
            }
            for h in hits
        ]
        return {"ok": True, "query": args.query, "passages": formatted}