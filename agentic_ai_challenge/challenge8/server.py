import csv
import sqlite3
from pathlib import Path
from typing import Any

import uvicorn
from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

PACKAGE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PACKAGE_DIR / "data"
DB_PATH = DATA_DIR / "orders.db"
CATALOG_PATH = DATA_DIR / "catalog.csv"
POLICIES_DIR = DATA_DIR / "policies"

# Bearer tokens -> allowed scopes
TOKENS: dict[str, set[str]] = {
    "meridian-read-token": {"read"},
    "meridian-write-token": {"read", "write"},
}
WRITE_TOOLS = {"update_order_status"}

mcp = MCPServer("meridian-ops")


# --- READ TOOLS ---
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
def lookup_order(order_id: str) -> dict[str, Any]:
    """Fetch order status, customer, and items from orders.db by order_id."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.strip(),)).fetchone()
        if not row:
            return {"found": False, "order_id": order_id}
        return {"found": True, **dict(row)}


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
def search_catalog(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search product catalog.csv by SKU, name, or category."""
    q = query.strip().lower()
    matches: list[dict[str, Any]] = []
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if q in " ".join(row.values()).lower():
                matches.append(dict(row))
            if len(matches) >= limit:
                break
    return matches


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
def check_stock(sku: str) -> dict[str, Any]:
    """Check available inventory quantity and unit price for a given SKU."""
    target = sku.strip().upper()
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row_sku = (row.get("sku") or row.get("SKU") or "").strip().upper()
            if row_sku == target:
                return {"found": True, **dict(row)}
    return {"found": False, "sku": sku}


# --- WRITE TOOL (Requires 'write' scope) ---
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
def update_order_status(order_id: str, new_status: str) -> dict[str, Any]:
    """Update the status of an order in orders.db (requires write scope)."""
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "UPDATE orders SET status = ? WHERE order_id = ?",
            (new_status.strip(), order_id.strip()),
        )
        conn.commit()
        return {"updated": cur.rowcount > 0, "order_id": order_id, "new_status": new_status}


# --- RESOURCES (Policy Documents) ---
@mcp.resource("policy://{filename}")
def get_policy_document(filename: str) -> str:
    """Read a company policy markdown/text file by filename."""
    safe_path = (POLICIES_DIR / Path(filename).name).resolve()
    if not safe_path.exists() or safe_path.parent != POLICIES_DIR.resolve():
        raise FileNotFoundError(f"Policy not found: {filename}")
    return safe_path.read_text(encoding="utf-8")


# --- PROMPT ---
@mcp.prompt("delay-apology")
def delay_apology_prompt(customer_name: str, order_id: str, new_eta: str) -> str:
    """Draft a customer delay apology email referencing Meridian's shipping policy."""
    return (
        f"Write a concise, polite delay apology email to {customer_name} regarding order {order_id}. "
        f"Provide the updated ETA ({new_eta}), explain any applicable shipping-delay credit from "
        "policy://shipping.md, and offer direct support contact details."
    )


# --- HTTP AUTH & SCOPE MIDDLEWARE ---
class BearerScopeMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return JSONResponse({"error": "Unauthorized: missing Bearer token"}, status_code=401)

        token = auth.removeprefix("Bearer ").strip()
        scopes = TOKENS.get(token)
        if not scopes:
            return JSONResponse({"error": "Unauthorized: invalid token"}, status_code=401)

        # Spec 2026-07-28 carries Mcp-Method and Mcp-Name in headers; also inspect body fallback
        method = request.headers.get("Mcp-Method", "")
        tool_name = request.headers.get("Mcp-Name", "")
        if not method or (method == "tools/call" and not tool_name):
            try:
                body = await request.json()
                method = method or body.get("method", "")
                tool_name = tool_name or body.get("params", {}).get("name", "")
            except Exception:
                pass

        if method == "tools/call" and tool_name in WRITE_TOOLS and "write" not in scopes:
            return JSONResponse(
                {"error": f"Forbidden: token lacks 'write' scope for tool '{tool_name}'"},
                status_code=403,
            )

        return await call_next(request)


def run_stdio() -> None:
    mcp.run(transport="stdio")


def run_http(host: str = "127.0.0.1", port: int = 8008) -> None:
    # Stateless Streamable HTTP (no Mcp-Session-Id handshake, spec 2026-07-28)
    app = mcp.streamable_http_app(stateless_http=True)
    app.add_middleware(BearerScopeMiddleware)
    uvicorn.run(app, host=host, port=port)