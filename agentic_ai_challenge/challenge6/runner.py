import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .tools import MeridianToolbox

SYSTEM_PROMPT = """
You are Desk, an operations and customer support assistant for Meridian Supply Co.
Use the provided tools whenever you need order status, product catalog specs/pricing, policy rules, or exact arithmetic.
Never guess database records, prices, or calculations—always verify via tools first, then give a clear, grounded answer.
""".strip()


def _to_bedrock_tool_config(toolbox: MeridianToolbox) -> dict[str, Any]:
    """Convert Ollama/OpenAI-style tool definitions from MeridianToolbox to Bedrock toolConfig."""
    raw_tools = toolbox.get_tool_schemas() if hasattr(toolbox, "get_tool_schemas") else toolbox.tools_schema
    bedrock_tools = []
    for t in raw_tools:
        fn = t.get("function", t)
        bedrock_tools.append(
            {
                "toolSpec": {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "inputSchema": {"json": fn.get("parameters", {"type": "object", "properties": {}})},
                }
            }
        )
    return {"tools": bedrock_tools}


def _log_tool_event(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_single_round_tools(
    question: str,
    toolbox: MeridianToolbox,
    bedrock_client: Any,
    model: str,
    log_path: Path,
    debug: bool = False,
) -> str:
    tool_config = _to_bedrock_tool_config(toolbox)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": question}]}
    ]

    # Round 1: Model decides whether to invoke tools
    resp1 = bedrock_client.converse(
        modelId=model,
        messages=messages,
        system=[{"text": SYSTEM_PROMPT}],
        toolConfig=tool_config,
        inferenceConfig={"maxTokens": 1024},
    )

    assistant_msg = resp1["output"]["message"]
    content_blocks = assistant_msg.get("content", [])
    tool_uses = [blk["toolUse"] for blk in content_blocks if "toolUse" in blk]

    if not tool_uses:
        return "".join(blk.get("text", "") for blk in content_blocks).strip()

    # Execute requested tools and collect toolResult blocks
    messages.append(assistant_msg)
    tool_result_blocks: list[dict[str, Any]] = []

    for tu in tool_uses:
        tu_id = tu["toolUseId"]
        name = tu["name"]
        args = tu.get("input", {})

        t0 = time.perf_counter()
        result_str = toolbox.execute(name, args)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        if debug:
            print(f"\n[DEBUG TOOL] {name}({json.dumps(args)}) -> {elapsed_ms}ms")
            print(f"  Output: {result_str}")

        _log_tool_event(
            log_path,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "question": question,
                "tool": name,
                "arguments": args,
                "output": result_str,
                "latency_ms": elapsed_ms,
                "model": model,
            },
        )

        tool_result_blocks.append(
            {
                "toolResult": {
                    "toolUseId": tu_id,
                    "content": [{"text": str(result_str)}],
                }
            }
        )

    messages.append({"role": "user", "content": tool_result_blocks})

    # Round 2: Model synthesizes the final response from tool outputs
    resp2 = bedrock_client.converse(
        modelId=model,
        messages=messages,
        system=[{"text": SYSTEM_PROMPT}],
        toolConfig=tool_config,
        inferenceConfig={"maxTokens": 1024},
    )
    final_blocks = resp2["output"]["message"].get("content", [])
    return "".join(blk.get("text", "") for blk in final_blocks).strip()