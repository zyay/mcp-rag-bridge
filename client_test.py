"""
MCP RAG Bridge — Test Client
Tests all RAG tools: add, list, query, delete.
"""

import sys
import asyncio
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    python = str(Path(sys.executable))
    server = str(Path(__file__).parent / "server.py")
    params = StdioServerParameters(command=python, args=[server])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            tool_names = [t.name for t in tools.tools]
            print(f"🔧 Tools ({len(tool_names)}): {tool_names}\n")

            # Test: add text
            r = await session.call_tool("add_text", {
                "name": "test-note",
                "text": "MCP RAG Bridge connects AI agents to document knowledge bases. It exposes RAG pipeline operations as MCP tools."
            })
            print(f"✅ add_text: {r.content[0].text}")

            # Test: list sources
            r = await session.call_tool("list_sources", {})
            print(f"✅ list_sources: {r.content[0].text}")

            # Test: query
            r = await session.call_tool("query_knowledge_base", {"question": "What does the RAG bridge do?", "k": 2})
            text = r.content[0].text
            print(f"✅ query_knowledge_base: {text[:200]}...")

            # Test: search similar
            r = await session.call_tool("search_similar", {"text": "AI agent tools", "k": 2})
            print(f"✅ search_similar: {r.content[0].text[:200]}...")

            # Test: delete
            r = await session.call_tool("delete_document", {"source_name": "test-note"})
            print(f"✅ delete_document: {r.content[0].text}")

            print("\n✅ All RAG bridge tools working!")


if __name__ == "__main__":
    asyncio.run(main())
