"""Offline demo of the safeguards, using a scripted fake LLM (no model needed).

    python assignment/test_agent_safeguards.py
"""
import asyncio

from part_d_react import SAFE_STOP, run_agent
from mcp_common import connect


def scripted(*calls):
    """A fake LLM that replays the given decisions, repeating the last one."""
    queue = list(calls)

    def llm(messages, tools):
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, str):
            return {"content": item, "tool_calls": []}
        return {"content": "", "tool_calls": [{"id": "t", "name": item[0], "arguments": item[1]}]}
    return llm


async def main():
    async with connect() as (session, tools, llm_tools):
        by_name = {t.name: t for t in tools}
        print("### TEST 1: invalid name, malformed arguments, tool error, repeat, then stop")
        out = await run_agent(session, by_name, llm_tools, "test", scripted(
            ("book_table", {}), ("search", "not json"), ("get_document", {"wrong": 1}),
            ("list_documents", {}), ("list_documents", {}), "done"))
        assert out == "done"
        print("\n### TEST 2: a model that never stops hits the iteration limit")
        out = await run_agent(session, by_name, llm_tools, "test", scripted(("list_documents", {})))
        assert out == SAFE_STOP
    print("\nALL SAFEGUARD TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
