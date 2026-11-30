"""Part C: question -> LLM tool decision -> MCP call -> context -> answer.

    python assignment/part_c_rag.py             # the six test questions
    python assignment/part_c_rag.py "question"  # your own question
"""
import asyncio
import sys

from llm import MODEL, chat
from mcp_common import connect, result_text

NOT_AVAILABLE = "That information is not available in the café documents."
QUESTIONS = [
    "What items are available on your menu?",
    "Do you have any vegetarian options?",
    "What is your best-selling coffee?",
    "Do you serve matcha?",                   # not on the menu
    "What is today's special?",
    "Do you have any discount on any card?",  # no card discount in the documents
    "What is your speciality?",
]
DECIDE = ("You answer questions about The Wandering Kettle cafe. You know nothing about it "
          "yourself, so call a tool to look the information up.")
ANSWER = ("Answer using ONLY the reference text. Do not use outside knowledge or guess. "
          f"If the reference does not state the answer, reply exactly: {NOT_AVAILABLE}")


async def ask(session, tools, question):
    print(f"\n{'=' * 70}\n[1] User question: {question}")
    decision = chat([{"role": "system", "content": DECIDE},
                     {"role": "user", "content": question}], tools)
    if decision["tool_calls"]:
        call = decision["tool_calls"][0]
        name, args = call["name"], call["arguments"]
        print(f"[2] LLM tool decision: {name}({args})")
    else:
        # Safeguard: the application never lets the model answer without evidence.
        name, args = "search", {"query": question}
        print("[2] LLM chose no tool; application forces a search")
    if name == "search" and isinstance(args, dict):
        args = {**args, "top_k": 6}  # broad questions (whole menu) need several sections
    try:
        result = await session.call_tool(name, args)
        context, failed = result_text(result), result.is_error
    except Exception as e:
        context, failed = f"{e}", True
    if failed:
        print(f"[3] Tool failed: {context}")
        return
    print(f"[3] MCP tools/call {name} done\n[4] Retrieved context:\n{context[:600]}...")
    reply = chat([{"role": "system", "content": ANSWER},
                  {"role": "user", "content": f"[Reference]\n{context}\n\n[Question]\n{question}"}])
    print(f"[5] LLM response:\n{reply['content'].strip()}")


async def main():
    print(f"Model: {MODEL}")
    async with connect() as (session, _, tools):
        for question in sys.argv[1:] or QUESTIONS:
            try:
                await ask(session, tools, question)
            except Exception as e:  # one failed question must not end the run
                print(f"FAILED for this question: {e}")


if __name__ == "__main__":
    asyncio.run(main())
