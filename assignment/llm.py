"""One small LLM interface used by Part C and Part D.

Default: local Ollama (no key needed).
Backup:  any OpenAI-compatible API, enabled by setting LLM_API_KEY,
         LLM_BASE_URL and LLM_MODEL. The key is read from the environment only.

chat() returns {"content": str, "tool_calls": [{"id","name","arguments"}]}.
"""
import json
import os
import time
import urllib.error
import urllib.request

API_KEY = os.environ.get("LLM_API_KEY")
MODEL = os.environ.get("LLM_MODEL") if API_KEY else os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")


def chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
    return _api(messages, tools) if API_KEY else _ollama(messages, tools)


def _ollama(messages, tools):
    import ollama
    converted = []
    for m in messages:
        if m["role"] == "tool":
            converted.append({"role": "tool", "tool_name": m["name"], "content": m["content"]})
        elif m.get("tool_calls"):
            converted.append({"role": "assistant", "content": m.get("content", ""), "tool_calls": [
                {"function": {"name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], dict) else {}}}
                for c in m["tool_calls"]]})
        else:
            converted.append(m)
    # 4096 keeps memory use modest on a laptop and still fits the agent history.
    for attempt in (1, 2, 3):
        try:
            reply = ollama.chat(model=MODEL, messages=converted, tools=tools,
                                options={"temperature": 0, "num_ctx": 4096}).message
            break
        except ollama.ResponseError as e:
            if attempt == 3 or e.status_code != 500:
                raise
            print(f"(model stopped; retrying, attempt {attempt + 1} of 3)")
            time.sleep(15)
    calls = [{"id": f"call_{i}", "name": c.function.name, "arguments": dict(c.function.arguments)}
             for i, c in enumerate(reply.tool_calls or [])]
    return {"content": reply.content or "", "tool_calls": calls}


def _api(messages, tools):
    converted = []
    for m in messages:
        if m["role"] == "tool":
            converted.append({"role": "tool", "tool_call_id": m["id"], "content": m["content"]})
        elif m.get("tool_calls"):
            converted.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                {"id": c["id"], "type": "function", "function": {
                    "name": c["name"],
                    "arguments": c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"])}}
                for c in m["tool_calls"]]})
        else:
            converted.append(m)
    body = {"model": MODEL, "messages": converted, "temperature": 0}
    if tools:
        body["tools"] = tools
    request = urllib.request.Request(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}",
                 "User-Agent": "kettle-assignment"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            reply = json.load(response)["choices"][0]["message"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"API error {e.code}: {e.read().decode()[:300]}") from None
    calls = []
    for c in reply.get("tool_calls") or []:
        raw = c["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = raw  # left as text; the agent reports it as malformed
        calls.append({"id": c["id"], "name": c["function"]["name"], "arguments": args})
    return {"content": reply.get("content") or "", "tool_calls": calls}
