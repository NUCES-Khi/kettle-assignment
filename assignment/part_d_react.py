"""Part D: an iterative ReAct agent. The loop is written out; no agent framework.

Reason  = the LLM reads the history and decides   (chat)
Action  = the APPLICATION runs the chosen tool    (session.call_tool)
Observe = the result is appended to the history   (messages)

    python assignment/part_d_react.py             # the challenge question
    python assignment/part_d_react.py "question"
"""
import asyncio
import json
import re
import sys

from llm import MODEL, chat
from mcp_common import connect, result_text

MAX_STEPS = 8
CHALLENGE = ("I'm planning to visit the café with my cat. Can I sit outside, what food options "
             "are available, and are there any allergy considerations I should know about?")

SYSTEM = """You are the assistant of The Wandering Kettle cafe. You know nothing about the cafe except what tools return.
Work step by step: before each tool call, write one short sentence saying what information is still missing.
Make one tool call at a time. Search each part of the question separately (pets and outdoor seating, food menu, allergies).
Do not repeat a call. When you have enough evidence, stop calling tools and answer in exactly this form:
CONFIRMED: facts stated in the tool results, each followed by its source file in brackets.
NOT FOUND: parts of the question the documents do not answer.
Never invent a policy or menu item. A rule about one animal (for example dogs) is NOT a rule about another (for example cats); say so.
A list of plant based items is only part of the menu; never describe the whole menu as plant based."""

SAFE_STOP = ("I could not finish within the step limit. I will not guess; "
             "please confirm the remaining details with the café staff.")


# Application-level completeness check. A small model tends to stop early, so each
# topic the user asked about must have had its own tool call before an answer is accepted.
# name: (words in the question, words in a tool call, fallback query)
TOPICS = {
    "pets and outdoor seating": (r"\b(cat|dog|pet|outside|outdoor)", r"\b(pets?|cats?|dogs?|animals?)\b", "pets and animals outside"),
    "food menu": (r"\b(food|eat)", r"\b(food|menu|dish|meal|sandwich|pastr)", "food menu"),
    "allergies": (r"\b(allerg)", r"\b(allerg|nut|dairy|milk|wheat|gluten|egg)", "allergy ingredients"),
}


def missing_topics(question, calls_made) -> list[str]:
    done = " ".join(calls_made).lower()
    return [t for t, (asked, searched, _) in TOPICS.items()
            if re.search(asked, question.lower()) and not re.search(searched, done)]


# Which retrieved passages count as evidence for each topic: (source file, section; None = any)
EVIDENCE = {
    "pets and outdoor seating": ("faq.txt", "ANIMALS"),
    "food menu": ("menu_food.txt", None),
    "allergies": ("allergens.txt", None),
}


def grounded_answer(question, evidence) -> str:
    """Final answer for the checked topics, quoted word for word from the tool results.

    The small model once claimed almond croissants are nut-free, so its own wording
    is not trusted for facts such as allergies.
    """
    passages = {}
    for block in re.split(r"(?m)^\[\d+\] source: ", evidence)[1:]:
        header, _, text = block.partition("\n")
        match = re.match(r"(\S+) \| section: (.+?) \(distance", header)
        if match:
            lines = [l for l in text.strip().splitlines()
                     if not l.startswith("The Wandering Kettle -") and l != match[2]]
            passages[match.groups()] = " ".join(" ".join(lines).split())

    confirmed, missing = [], []
    for topic, (asked, _, _) in TOPICS.items():
        if not re.search(asked, question.lower()):
            continue
        source, section = EVIDENCE[topic]
        found = [(s, t) for (f, s), t in passages.items() if f == source and section in (None, s)]
        if not found:
            missing.append(f"- No passage about {topic} was retrieved.")
            continue
        confirmed.append(f"\n{topic.upper()}")
        confirmed += [f"- {s}: {t} [{source}]" for s, t in found]
    if re.search(r"\bcats?\b", question.lower()) and not re.search(r"\bcats?\b", evidence.lower()):
        missing.append("- Cats are not mentioned in the retrieved documents, so whether a cat may sit "
                       "outside is unconfirmed. The dog rule does not cover cats. Please ask the staff.")
    return "\n".join(["CONFIRMED (quoted from the documents):", *confirmed, "",
                      "NOT FOUND:", *(missing or ["- Nothing."])])


def cat_warning(question, evidence) -> str:
    cat = r"\bcats?\b"
    if re.search(cat, question.lower()) and not re.search(cat, evidence.lower()):
        return ("\n\nAPPLICATION CHECK: the retrieved documents never mention cats. Any statement that "
                "cats are allowed is NOT confirmed (the dog rule does not cover cats). Please ask the staff.")
    return ""


def check_call(name, args, tools_by_name) -> str | None:
    """Return an error message for a bad call, or None if it is acceptable."""
    if name not in tools_by_name:
        return f"unknown tool '{name}'. Available tools: {', '.join(tools_by_name)}"
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    schema = tools_by_name[name].input_schema
    properties = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if k not in args]
    unknown = [k for k in args if k not in properties]
    if missing or unknown:
        return f"bad arguments. missing={missing} unknown={unknown} allowed={list(properties)}"
    types = {"string": str, "integer": int}
    for key, value in args.items():
        expected = types.get(properties[key].get("type"))
        if expected and not isinstance(value, expected):
            return f"argument '{key}' must be of type {properties[key]['type']}"
        if expected is str and not value.strip():
            return f"argument '{key}' must not be empty"
    return None


async def run_agent(session, tools_by_name, llm_tools, question, llm=chat) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    seen = set()
    used_tool = False
    calls_made, evidence, rejections = [], "", 0

    for step in range(1, MAX_STEPS + 1):
        print(f"\n----- Iteration {step}/{MAX_STEPS} -----")
        decision = llm(messages, llm_tools)

        if decision["content"].strip() and decision["tool_calls"]:
            print(f"REASON : {decision['content'].strip()}")

        missing = missing_topics(question, calls_made)
        if not decision["tool_calls"] and missing and rejections >= 2:
            # Last resort, clearly logged: the application picks the search itself.
            print(f"FALLBACK: model kept stopping early; application searches for '{missing[0]}'")
            decision = {"content": "", "tool_calls": [{
                "id": f"fallback_{step}", "name": "search",
                "arguments": {"query": TOPICS[missing[0]][2], "top_k": 4}}]}

        if not decision["tool_calls"] and missing:
            rejections += 1
            print(f"DECIDE : answer rejected, no search yet for: {', '.join(missing)}")
            messages.append({"role": "assistant", "content": decision["content"]})
            messages.append({"role": "user", "content":
                             f"Not complete. You have not searched for: {', '.join(missing)}. "
                             f"Call the search tool now for: {missing[0]}."})
            continue

        if not decision["tool_calls"]:
            answer = decision["content"].strip()
            if not used_tool or not answer:
                print("DECIDE : rejected an answer with no evidence (or an empty one)")
                messages.append({"role": "user", "content":
                                 "Use a tool to gather evidence first, then answer."})
                continue
            print("DECIDE : final answer -> stop")
            if any(re.search(asked, question.lower()) for asked, _, _ in TOPICS.values()):
                print(f"MODEL DRAFT (not verified):\n{answer}")
                return grounded_answer(question, evidence)
            return answer + cat_warning(question, evidence)

        # One action per iteration, so each observation informs the next choice.
        call = decision["tool_calls"][0]
        name, args = call["name"], call["arguments"]
        if name == "search" and isinstance(args, dict):
            args = {**args, "top_k": 6}  # enough sections to cover a whole menu or allergy sheet
            call = {**call, "arguments": args}
        print(f"ACTION : {name}  arguments={json.dumps(args, ensure_ascii=False)}")
        messages.append({"role": "assistant", "content": decision["content"], "tool_calls": [call]})

        error = check_call(name, args, tools_by_name)
        key = (name, json.dumps(args, sort_keys=True, default=str).lower())
        if error is None and key in seen:
            error = "you already made this exact call. Use the earlier result, try another query, or answer."

        if error:
            observation = f"ERROR: {error}"
        else:
            seen.add(key)
            try:
                result = await session.call_tool(name, args)
                observation = result_text(result)
                if result.is_error:
                    observation = f"ERROR: {observation}"
                else:
                    used_tool = True
                    calls_made.append(json.dumps(args))
                    evidence += observation
            except Exception as e:  # the loop must survive a failing tool
                observation = f"ERROR: tool failed: {e}"

        print(f"OBSERVE: {observation[:500]}{' ...[shortened in log]' if len(observation) > 500 else ''}")
        messages.append({"role": "tool", "id": call["id"], "name": name, "content": observation})

    print("\nDECIDE : maximum iterations reached -> safe stop")
    return SAFE_STOP


async def main():
    question = " ".join(sys.argv[1:]) or CHALLENGE
    print(f"Model: {MODEL}\nQuestion: {question}")
    async with connect() as (session, tools, llm_tools):
        answer = await run_agent(session, {t.name: t for t in tools}, llm_tools, question)
    print(f"\n===== FINAL ANSWER =====\n{answer}")


if __name__ == "__main__":
    asyncio.run(main())
