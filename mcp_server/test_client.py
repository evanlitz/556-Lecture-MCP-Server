"""Test the MCP server over the real protocol: start it, list its tools, call each one.

Run from the project root:  python mcp_server/test_client.py
"""

import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server = StdioServerParameters(command=sys.executable, args=["mcp_server/server.py"])


async def main():
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("TOOLS:")
            for tool in tools.tools:
                print(f"- {tool.name}: {tool.description.splitlines()[0]}")
            print()

            calls = [
                ("list_lectures", {}),
                ("search_lectures", {"query": "How fast is the Taalas HC1 chip?", "k": 2}),
                ("arxiv_search", {"topic": "Group Relative Policy Optimization", "max_results": 2}),
            ]
            for name, args in calls:
                result = await session.call_tool(name, args)
                print(f"CALL {name}({args})")
                print(result.content[0].text[:800])
                print()


asyncio.run(main())
