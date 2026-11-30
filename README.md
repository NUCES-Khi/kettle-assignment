# Wandering Kettle assignment: setup

Based on https://github.com/t-ishii66/mcp-rag-from-scratch (the teaching material and base code are the original author's).

## What changed
| File | Purpose |
|---|---|
| `src/server/chunking.py` | Part A improvement: section chunks + metadata |
| `src/server/indexer.py`, `main.py` | build and search the chunk collection |
| `assignment/part_a_compare.py` | Part A before/after test |
| `assignment/part_c_rag.py` | Part C: six questions + safeguards |
| `assignment/part_d_react.py` | Part D: ReAct agent |
| `assignment/test_agent_safeguards.py` | error handling and step limit demo |
| `assignment/llm.py`, `mcp_common.py` | shared helpers |
| `run_all.sh` | run everything, save output to `evidence/` |

## Run (Docker Desktop open, terminal in this folder)
```bash
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:1.7b
docker compose exec app bash
# now inside the container:
uv run rag-index
bash run_all.sh
```
The first run downloads several GB. Each LLM question can take a while on CPU.
Run `uv run rag-index` again whenever the documents change.

Single parts: `uv run python assignment/part_d_react.py`

If the agent chooses tools badly and you have 8 GB+ RAM, try a bigger model:
`ollama pull qwen3:4b` (in the ollama container) and set `OLLAMA_MODEL=qwen3:4b` in `.env`.

## Backup only: an API instead of Ollama
Create a file named `.env` (already ignored by git; never commit or screenshot it):
```
LLM_API_KEY=...
LLM_BASE_URL=...   # the provider's OpenAI-compatible base URL
LLM_MODEL=...      # a model of theirs that supports tool calling
```
Then `docker compose up -d` again. This covers Part C (`assignment/`) and Part D.
`steps/04_rag.py` still uses Ollama. To skip Ollama's large download: `docker compose up -d --build --no-deps app`.

## Tests
`uv run pytest` runs the starter tests. `DEMO_SCRIPT.md` has the video outline.

## Push to your own GitHub
Create an empty repository on github.com, then:
```bash
git init && git add . && git commit -m "Wandering Kettle assistant"
git branch -M main && git remote add origin <your repo URL> && git push -u origin main
```
