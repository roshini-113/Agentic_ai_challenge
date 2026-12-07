import json
import os
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

from .context_manager import BudgetMeter, compact_history, est_tokens
from .memory_tools import DynamicToolbox

SYSTEM_PROMPT = """
You are Desk, a long-running operations agent for Meridian Supply Co.
Context is a strict budget—follow these rules:
1. Check `read_customer_memory` when a customer is mentioned, and save durable preferences with `write_customer_memory`.
2. Business tools (orders, catalog, updates) are loaded on demand—call `search_tools` to load them when needed.
3. For multi-step tasks, record key IDs and progress in `notes.md` via `update_scratchpad`, and call `read_scratchpad` if history was compacted.
4. Never delete or bulk-modify records without explicit confirmation of specific IDs.
""".strip()


def _bedrock_client() -> Any:
    return boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        config=Config(read_timeout=int(os.getenv("BEDROCK_TIMEOUT", "180")), connect_timeout=30),
    )


def run_context_engineered_agent(
    goal: str,
    toolbox: DynamicToolbox,
    max_steps: int = 60,
    compact_threshold_tokens: int = 3500,
    enable_caching: bool = True,
    apply_hygiene: bool = True,
    enable_compaction: bool = True,
) -> tuple[str, BudgetMeter]:
    bedrock = _bedrock_client()
    model_id = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
    meter = BudgetMeter()

    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": goal}]}]

    for step in range(1, max_steps + 1):
        # 1. Compact older turns if history crosses budget threshold
        if enable_compaction and est_tokens(messages) > compact_threshold_tokens:
            print(f"[Step {step}] Compacting history (exceeded {compact_threshold_tokens} est. tokens)...")
            messages = compact_history(bedrock, model_id, goal, messages, keep_recent=4)

        active_specs = toolbox.get_active_tool_specs()
        tools_payload: list[dict[str, Any]] = list(active_specs)
        system_payload: list[dict[str, Any]] = [{"text": SYSTEM_PROMPT}]

        # 2. Attach Bedrock prompt cachePoints to the stable prefix (system + tools)
        if enable_caching:
            system_payload.append({"cachePoint": {"type": "default"}})
            if tools_payload:
                tools_payload.append({"cachePoint": {"type": "default"}})

        resp = bedrock.converse(
            modelId=model_id,
            messages=messages,
            system=system_payload,
            toolConfig={"tools": tools_payload},
            inferenceConfig={"maxTokens": 1500},
        )

        usage = resp.get("usage", {})
        b = meter.record(step, SYSTEM_PROMPT, active_specs, messages, usage)
        print(
            f"[Step {step}] Tools={len(active_specs)} | EstIn={b.est_total_in} "
            f"(Sys={b.system_tok}, Tools={b.tools_tok}, Hist={b.history_tok}, Res={b.results_tok}) | "
            f"API_In={b.api_in_tok} CacheRead={b.cache_read_tok}"
        )

        assistant_msg = resp["output"]["message"]
        blocks = assistant_msg.get("content", [])
        tool_uses = [blk["toolUse"] for blk in blocks if "toolUse" in blk]

        if not tool_uses:
            final_text = "".join(blk.get("text", "") for blk in blocks).strip()
            return final_text, meter

        messages.append(assistant_msg)
        result_blocks: list[dict[str, Any]] = []

        for tu in tool_uses:
            name = tu["name"]
            args = tu.get("input", {})
            print(f"   -> {name}({json.dumps(args)})")
            out = toolbox.execute(name, args, apply_hygiene=apply_hygiene)
            result_blocks.append(
                {
                    "toolResult": {
                        "toolUseId": tu["toolUseId"],
                        "content": [{"text": out}],
                    }
                }
            )

        messages.append({"role": "user", "content": result_blocks})

    return "Stopped: reached max_steps.", meter