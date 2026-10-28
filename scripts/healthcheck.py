#!/usr/bin/env python3
"""Verify that the installed server can discover its MCP tools."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


async def main() -> int:
    from src.server import mcp

    tools = await mcp.get_tools()
    print(f"tool_count={len(tools)}")
    if len(tools) != 14:
        print("Expected 14 tools", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
