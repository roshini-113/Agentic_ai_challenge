import json
import os
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

from .harness import HookManager, PermissionEngine, SessionLog
from .tools import HarnessToolbox


def _bedrock_client() -> Any:
    return boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        config=Config(read_timeout=int(os.getenv("BEDROCK_TIMEOUT", "180")), connect_timeout=30),
    )


def build_system_prompt(agents_md_path: Path, toolbox: HarnessToolbox) -> str:
    rules = agents_md_path.read_text(encoding="utf-8") if agents_md_path.exists() else ""
    skill_lines = [
        f"- `{s['name']}`: {s['description']}"
        for s in toolbox.skills.list_summaries()
    ]
    skills_block = "\n".join(skill_lines) if skill_lines else "(No skills installed)"
    return (
        f"{rules}\n\n"
        "## Available Skills (Call `load_skill` to read full instructions when relevant)\n"
        f"{skills_block}"
    ).strip()


def run_harnessed_agent(
    goal: str | None,
    agents_md_path: Path,
    toolbox: HarnessToolbox,
    permissions: PermissionEngine,
    hooks: HookManager,
    session: SessionLog,
    max_steps: int = 20,
) -> str:
    bedrock = _bedrock_client()
    model_id = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
    system_prompt = build_system_prompt(agents_md_path, toolbox)

    messages = session.load_messages()
    if messages:
        print(f"[Session {session.session_id}] Resumed with {len(messages)} persisted messages.")
    else:
        if not goal:
            raise ValueError("A goal is required when starting a new session.")
        first_msg = {"role": "user", "content": [{"text": goal}]}
        messages.append(first_msg)
        session.append_message(first_msg)
        print(f"[Session {session.session_id}] Started new session.")

    tool_config = {"tools": toolbox.get_tool_specs()}

    for step in range(1, max_steps + 1):
        resp = bedrock.converse(
            modelId=model_id,
            messages=messages,
            system=[{"text": system_prompt}],
            toolConfig=tool_config,
            inferenceConfig={"maxTokens": 1500},
        )

        assistant_msg = resp["output"]["message"]
        messages.append(assistant_msg)
        session.append_message(assistant_msg)

        blocks = assistant_msg.get("content", [])
        tool_uses = [b["toolUse"] for b in blocks if "toolUse" in b]

        # On-stop hook verification gate
        if not tool_uses:
            final_text = "".join(b.get("text", "") for b in blocks).strip()
            ok_stop, stop_msg = hooks.run_on_stop(final_text)
            if ok_stop:
                return final_text

            print(f"[Step {step}] {stop_msg}")
            retry_msg = {"role": "user", "content": [{"text": stop_msg}]}
            messages.append(retry_msg)
            session.append_message(retry_msg)
            continue

        result_blocks: list[dict[str, Any]] = []
        for tu in tool_uses:
            name = tu["name"]
            args = tu.get("input", {})
            print(f"[Step {step}] Requesting {name}({json.dumps(args)})")

            # 1. Pre-tool hook
            ok_pre, mod_args, pre_msg = hooks.run_pre(name, args)
            if not ok_pre:
                output = f"BLOCKED BY PRE-HOOK: {pre_msg}"
            else:
                # 2. Permission gate (allow / ask / deny)
                allowed, perm_msg = permissions.enforce(name, mod_args)
                if not allowed:
                    output = perm_msg
                else:
                    output = toolbox.execute(name, mod_args)

            # 3. Post-tool audit hook
            hooks.run_post(name, args, output)
            print(f"         -> {output[:180]}")

            result_blocks.append(
                {
                    "toolResult": {
                        "toolUseId": tu["toolUseId"],
                        "content": [{"text": output}],
                    }
                }
            )

        user_res_msg = {"role": "user", "content": result_blocks}
        messages.append(user_res_msg)
        session.append_message(user_res_msg)

    return "Stopped: reached max_steps."