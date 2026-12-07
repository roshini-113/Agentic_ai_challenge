import ast
import operator

ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero.")
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large.")
        return float(ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARYOPS:
        return float(ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand)))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> dict:
    """Safely evaluate an arithmetic expression and return structured result or error."""
    cleaned = expression.strip().replace(",", "").replace("₹", "").replace("$", "")
    if not cleaned:
        return {"ok": False, "error": "Empty expression."}
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_node(tree)
        # Format cleanly as int if exact whole number, else rounded float
        formatted = int(value) if value.is_integer() else round(value, 4)
        return {
            "ok": True,
            "expression": expression,
            "normalized_expression": cleaned,
            "result": formatted,
        }
    except Exception as exc:
        return {
            "ok": False,
            "expression": expression,
            "error": f"Invalid arithmetic expression: {exc}",
        }