"""Shared MCP connection code for Parts C and D."""
import os
import subprocess
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Never hand the API key to the server process; it has no use for it.
SERVER = StdioServerParameters(
    command=sys.executable, args=["-m", "server.main"],
    env={k: v for k, v in os.environ.items() if k != "LLM_API_KEY"})


@asynccontextmanager
async def connect():
    """Yield (session, MCP tools, the same tools in LLM format)."""
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            llm_tools = [{"type": "function", "function": {
                "name": t.name, "description": t.description or "",
                "parameters": t.input_schema}} for t in tools]
            yield session, tools, llm_tools


def result_text(result) -> str:
    return "\n".join(b.text for b in result.content if b.type == "text")
