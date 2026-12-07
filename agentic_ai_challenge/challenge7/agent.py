import json
import time
from dataclasses import dataclass, field
from typing import Any

from .tools import AgentToolbox

AGENT_SYSTEM_PROMPT = """
You are Desk, an autonomous operations agent for Meridian Supply Co.
You have access to tools for querying the orders database, searching the product catalog, searching company policies, performing exact math, and drafting/sending emails to the outbox.
Work step by step:
1. Gather all required facts using tools before taking any action or answering.
2. Never guess order IDs, SKUs, customer emails, prices, or policy rules.
3. If `manage_todo` is available, break complex multi-step tasks into a checklist and update items as you complete them.
4. Once all steps are complete, stop calling tools and provide a concise, grounded final summary.
""".strip()


@dataclass
class AgentConfig:
    max_steps: int = 10
    max_tokens: int = 16000
    max_seconds: float = 300.0
    max_duplicate_calls: int = 2


@dataclass
class AgentResult:
    final_answer: str
    stop_reason: str
    steps_taken: int
    total_tokens: int
    elapsed_sec: float
    trace: list[dict[str, Any]] = field(default_factory=list)


def _to_bedrock_tool_config(toolbox: AgentToolbox) -> dict[str, Any]:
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


def run_agent_loop(
    goal: str,
    toolbox: AgentToolbox,
    bedrock_client: Any,
    model: str,
    config: AgentConfig | None = None,
    live_trace: bool = True,
) -> AgentResult:
    cfg = config or AgentConfig()
    tool_config = _to_bedrock_tool_config(toolbox)

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": goal}]}
    ]

    trace: list[dict[str, Any]] = []
    seen_calls: dict[str, int] = {}
    total_tokens = 0
    steps_taken = 0
    start_time = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start_time
        if elapsed >= cfg.max_seconds:
            return AgentResult(
                final_answer="Stopped: maximum execution timeout reached before completing the task.",
                stop_reason="timeout",
                steps_taken=steps_taken,
                total_tokens=total_tokens,
                elapsed_sec=round(elapsed, 2),
                trace=trace,
            )

        if steps_taken >= cfg.max_steps:
            return AgentResult(
                final_answer="Stopped: maximum step budget reached before completing the task.",
                stop_reason="max_steps",
                steps_taken=steps_taken,
                total_tokens=total_tokens,
                elapsed_sec=round(elapsed, 2),
                trace=trace,
            )

        if total_tokens >= cfg.max_tokens:
            return AgentResult(
                final_answer="Stopped: maximum token budget reached before completing the task.",
                stop_reason="max_tokens",
                steps_taken=steps_taken,
                total_tokens=total_tokens,
                elapsed_sec=round(elapsed, 2),
                trace=trace,
            )

        steps_taken += 1
        resp = bedrock_client.converse(
            modelId=model,
            messages=messages,
            system=[{"text": AGENT_SYSTEM_PROMPT}],
            toolConfig=tool_config,
            inferenceConfig={"maxTokens": 2048},
        )

        usage = resp.get("usage", {})
        step_tokens = usage.get("inputTokens", 0) + usage.get("outputTokens", 0)
        total_tokens += step_tokens

        assistant_msg = resp["output"]["message"]
        content_blocks = assistant_msg.get("content", [])
        tool_uses = [blk["toolUse"] for blk in content_blocks if "toolUse" in blk]
        text_parts = [blk["text"] for blk in content_blocks if "text" in blk]

        if live_trace and text_parts:
            print(f"[Step {steps_taken}] Thought: {' '.join(text_parts).strip()}")

        # Stop condition: model finished without requesting more tools
        if not tool_uses:
            final_text = "\n".join(text_parts).strip()
            elapsed = time.perf_counter() - start_time
            if live_trace:
                print(f"[Done] Stop reason: completed | Steps: {steps_taken} | Tokens: {total_tokens} | {elapsed:.2f}s\n")
            return AgentResult(
                final_answer=final_text,
                stop_reason="completed",
                steps_taken=steps_taken,
                total_tokens=total_tokens,
                elapsed_sec=round(elapsed, 2),
                trace=trace,
            )

        messages.append(assistant_msg)
        tool_result_blocks: list[dict[str, Any]] = []

        for tu in tool_uses:
            tu_id = tu["toolUseId"]
            name = tu["name"]
            args = tu.get("input", {})
            call_sig = f"{name}:{json.dumps(args, sort_keys=True)}"
            seen_calls[call_sig] = seen_calls.get(call_sig, 0) + 1

            if seen_calls[call_sig] > cfg.max_duplicate_calls:
                elapsed = time.perf_counter() - start_time
                if live_trace:
                    print(f"[Stopped] Loop detected on repeated call: {call_sig}\n")
                return AgentResult(
                    final_answer=f"Stopped: loop detected on repeated tool call `{name}`.",
                    stop_reason="loop_detected",
                    steps_taken=steps_taken,
                    total_tokens=total_tokens,
                    elapsed_sec=round(elapsed, 2),
                    trace=trace,
                )

            t0 = time.perf_counter()
            output = toolbox.execute(name, args)
            tool_ms = round((time.perf_counter() - t0) * 1000, 2)

            if live_trace:
                print(f"[Step {steps_taken}] Tool: {name}({json.dumps(args)}) -> {tool_ms}ms")
                print(f"         Result: {str(output)[:220]}")

            trace.append(
                {
                    "step": steps_taken,
                    "tool": name,
                    "arguments": args,
                    "output": output,
                    "latency_ms": tool_ms,
                    "step_tokens": step_tokens,
                }
            )

            tool_result_blocks.append(
                {
                    "toolResult": {
                        "toolUseId": tu_id,
                        "content": [{"text": str(output)}],
                    }
                }
            )

        messages.append({"role": "user", "content": tool_result_blocks})