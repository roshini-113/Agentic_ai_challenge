import json
import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import boto3
import httpx
from botocore.config import Config
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client


def _bedrock_client() -> Any:
    return boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        config=Config(read_timeout=int(os.getenv("BEDROCK_TIMEOUT", "180")), connect_timeout=30),
    )


async def run_mcp_agent(goal: str, config_path: Path, max_steps: int = 12) -> str:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    bedrock = _bedrock_client()
    model_id = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")

    async with AsyncExitStack() as stack:
        tool_routes: dict[str, tuple[Client, str]] = {}
        bedrock_tools: list[dict[str, Any]] = []

        # 1. Discover tools dynamically from every configured MCP server
        for srv in cfg.get("servers", []):
            srv_name = srv["name"]
            if srv["transport"] == "stdio":
                params = StdioServerParameters(command=srv["command"], args=srv.get("args", []))
                client = await stack.enter_async_context(Client(params))
            else:
                headers = {"Authorization": f"Bearer {srv['token']}"} if srv.get("token") else {}
                http_client = await stack.enter_async_context(
                    httpx.AsyncClient(headers=headers, timeout=60.0)
                )
                transport = streamable_http_client(srv["url"], http_client=http_client)
                client = await stack.enter_async_context(Client(transport))

            tools_resp = await client.list_tools()
            for t in tools_resp.tools:
                exposed_name = f"{srv_name}__{t.name}"
                tool_routes[exposed_name] = (client, t.name)
                bedrock_tools.append(
                    {
                        "toolSpec": {
                            "name": exposed_name,
                            "description": f"[{srv_name}] {t.description or ''}",
                            "inputSchema": {"json": t.input_schema},                        }
                    }
                )

        print(f"Discovered {len(bedrock_tools)} MCP tools: {list(tool_routes.keys())}")

        messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": goal}]}]
        tool_config = {"tools": bedrock_tools}

        # 2. Autonomous Bedrock <-> MCP tool loop
        for step in range(1, max_steps + 1):
            resp = bedrock.converse(
                modelId=model_id,
                messages=messages,
                system=[{"text": "You are Desk. Use the discovered MCP tools to complete the user's request."}],
                toolConfig=tool_config,
                inferenceConfig={"maxTokens": 2048},
            )
            assistant_msg = resp["output"]["message"]
            blocks = assistant_msg.get("content", [])
            tool_uses = [b["toolUse"] for b in blocks if "toolUse" in b]

            if not tool_uses:
                return "".join(b.get("text", "") for b in blocks).strip()

            messages.append(assistant_msg)
            results_blocks: list[dict[str, Any]] = []

            for tu in tool_uses:
                exposed_name = tu["name"]
                args = tu.get("input", {})
                client, orig_tool_name = tool_routes[exposed_name]
                print(f"[Step {step}] Calling {exposed_name}({args})")

                mcp_res = await client.call_tool(orig_tool_name, arguments=args)
                out_text = "\n".join(getattr(c, "text", str(c)) for c in mcp_res.content)

                results_blocks.append(
                    {
                        "toolResult": {
                            "toolUseId": tu["toolUseId"],
                            "content": [{"text": out_text}],
                        }
                    }
                )

            messages.append({"role": "user", "content": results_blocks})

    return "Stopped: max_steps reached."