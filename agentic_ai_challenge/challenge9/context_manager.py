import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def est_tokens(obj: Any) -> int:
    """Fast ~4 chars/token estimator for budget breakdown."""
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return max(1, len(text) // 4)


@dataclass
class StepBudget:
    step: int
    system_tok: int
    tools_tok: int
    history_tok: int
    results_tok: int
    api_in_tok: int = 0
    api_out_tok: int = 0
    cache_read_tok: int = 0
    cache_write_tok: int = 0

    @property
    def est_total_in(self) -> int:
        return self.system_tok + self.tools_tok + self.history_tok + self.results_tok


@dataclass
class BudgetMeter:
    steps: list[StepBudget] = field(default_factory=list)

    def record(
        self,
        step: int,
        system_prompt: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        usage: dict[str, Any],
    ) -> StepBudget:
        sys_t = est_tokens(system_prompt)
        tool_t = est_tokens(tools)

        hist_t = 0
        res_t = 0
        for msg in messages:
            for blk in msg.get("content", []):
                if "toolResult" in blk:
                    res_t += est_tokens(blk["toolResult"])
                else:
                    hist_t += est_tokens(blk)

        entry = StepBudget(
            step=step,
            system_tok=sys_t,
            tools_tok=tool_t,
            history_tok=hist_t,
            results_tok=res_t,
            api_in_tok=usage.get("inputTokens", 0),
            api_out_tok=usage.get("outputTokens", 0),
            cache_read_tok=usage.get("cacheReadInputTokens", 0),
            cache_write_tok=usage.get("cacheWriteInputTokens", 0),
        )
        self.steps.append(entry)
        return entry

    def print_table(self, label: str = "Context Budget Breakdown") -> None:
        print(f"\n=== {label} ===")
        print(
            f"{'Step':>4} | {'Sys':>5} | {'Tools':>6} | {'Hist':>6} | {'Results':>7} | "
            f"{'API In':>7} | {'CacheRead':>9} | {'API Out':>7}"
        )
        print("-" * 74)
        for s in self.steps:
            print(
                f"{s.step:>4} | {s.system_tok:>5} | {s.tools_tok:>6} | {s.history_tok:>6} | "
                f"{s.results_tok:>7} | {s.api_in_tok:>7} | {s.cache_read_tok:>9} | {s.api_out_tok:>7}"
            )
        tot_in = sum(s.api_in_tok for s in self.steps)
        tot_cache = sum(s.cache_read_tok for s in self.steps)
        tot_out = sum(s.api_out_tok for s in self.steps)
        print("-" * 74)
        print(f"Total API Input: {tot_in} | Total Cache Read: {tot_cache} | Total API Output: {tot_out}\n")


class ToolResultStore:
    """Offloads large tool payloads to disk and returns a handle + paginated slice."""

    def __init__(self, blob_dir: Path, max_inline_chars: int = 900):
        self.blob_dir = blob_dir
        self.max_inline_chars = max_inline_chars
        self.blob_dir.mkdir(parents=True, exist_ok=True)

    def sanitize(self, tool_name: str, raw_output: str) -> str:
        if len(raw_output) <= self.max_inline_chars:
            return raw_output

        handle = f"{tool_name}_{uuid.uuid4().hex[:8]}.txt"
        blob_path = self.blob_dir / handle
        blob_path.write_text(raw_output, encoding="utf-8")

        preview = raw_output[:450]
        return (
            f"[TRUNCATED: {len(raw_output)} chars saved to handle '{handle}']\n"
            f"Preview:\n{preview}\n...\n"
            f"Call `read_blob(handle='{handle}', offset=0, limit=1200)` to inspect more."
        )

    def read_blob(self, handle: str, offset: int = 0, limit: int = 1200) -> str:
        safe_path = (self.blob_dir / Path(handle).name).resolve()
        if not safe_path.exists() or safe_path.parent != self.blob_dir.resolve():
            return f"Error: blob '{handle}' not found."
        text = safe_path.read_text(encoding="utf-8")
        chunk = text[offset : offset + limit]
        return f"[{handle} chars {offset}..{offset + len(chunk)} of {len(text)}]\n{chunk}"


def compact_history(
    bedrock_client: Any,
    model_id: str,
    goal: str,
    messages: list[dict[str, Any]],
    keep_recent: int = 4,
) -> list[dict[str, Any]]:
    """Summarize older messages into a dense checkpoint while preserving goal, IDs, and open items."""
    if len(messages) <= keep_recent + 1:
        return messages

    older = messages[1:-keep_recent]
    recent = messages[-keep_recent:]

    # Ensure `recent` does not start with an orphaned `toolResult` without its preceding `toolUse`
    while recent and any("toolResult" in b for b in recent[0].get("content", [])):
        older.append(recent.pop(0))

    if not older:
        return messages

    digest_lines: list[str] = []
    for m in older:
        role = m["role"]
        for blk in m.get("content", []):
            if "text" in blk:
                digest_lines.append(f"{role}: {blk['text'][:500]}")
            elif "toolUse" in blk:
                tu = blk["toolUse"]
                digest_lines.append(f"{role} called {tu['name']}({json.dumps(tu.get('input', {}))[:200]})")
            elif "toolResult" in blk:
                tr_txt = "".join(c.get("text", "") for c in blk["toolResult"].get("content", []))
                digest_lines.append(f"toolResult: {tr_txt[:300]}")

    prompt = (
        "Compress the execution history below into a concise, high-density state summary.\n"
        "You MUST preserve:\n"
        "1. Original goal and constraints\n"
        "2. All discovered IDs (order IDs, SKUs, customer names/emails, blob handles)\n"
        "3. Decisions already made and completed actions\n"
        "4. Remaining open items\n\n"
        f"Original Goal: {goal}\n\n"
        "History to compress:\n" + "\n".join(digest_lines)
    )

    resp = bedrock_client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 800},
    )
    summary = "".join(b.get("text", "") for b in resp["output"]["message"].get("content", [])).strip()

    compacted_header = {
        "role": "user",
        "content": [
            {
                "text": (
                    f"Original Goal: {goal}\n\n"
                    f"[COMPACTED HISTORY SUMMARY]\n{summary}\n\n"
                    "Re-read `notes.md` via `read_scratchpad` if needed and continue remaining steps."
                )
            }
        ],
    }
    return [compacted_header] + recent