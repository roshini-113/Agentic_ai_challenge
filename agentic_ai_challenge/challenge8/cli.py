import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from .client_agent import run_mcp_agent
from .server import run_http, run_stdio

load_dotenv(override=True)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "mcp_servers.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Challenge 8 - MCP Server & Client Agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Run meridian-ops MCP server")
    p_srv.add_argument("--transport", choices=["stdio", "http"], default="http")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8008)

    p_ask = sub.add_parser("run", help="Run MCP-powered agent on a goal")
    p_ask.add_argument("goal")
    p_ask.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_ask.add_argument("--max-steps", type=int, default=12)

    args = parser.parse_args()

    if args.cmd == "serve":
        if args.transport == "stdio":
            run_stdio()
        else:
            run_http(host=args.host, port=args.port)
        return 0

    if args.cmd == "run":
        answer = asyncio.run(run_mcp_agent(args.goal, config_path=args.config, max_steps=args.max_steps))
        print(f"\nDesk:\n{answer}\n")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())