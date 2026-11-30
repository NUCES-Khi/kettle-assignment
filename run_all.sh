#!/usr/bin/env bash
# Runs every part and saves the output in evidence/.  Usage (inside the app container):
#   bash run_all.sh
set -u -o pipefail
cd "$(dirname "$0")"
mkdir -p evidence
run() { echo; echo "########## $1"; shift; uv run python "$@" 2>&1 | tee "evidence/$LOG.txt" || echo "FAILED: $LOG" | tee -a evidence/failures.txt; }
rm -f evidence/failures.txt
LOG=a1_chromadb;   run "Part A: vector database"   steps/01_chromadb.py
LOG=a2_compare;    run "Part A: before/after"      assignment/part_a_compare.py
LOG=b1_raw;        run "Part B: raw JSON-RPC"      steps/02_mcp_raw.py
LOG=b2_sdk;        run "Part B: SDK"               steps/03_mcp_sdk.py
LOG=c0_step4;      run "Part C: starter RAG"       steps/04_rag.py
LOG=c1_questions;  run "Part C: six questions"     assignment/part_c_rag.py
LOG=d1_react;      run "Part D: ReAct challenge"   assignment/part_d_react.py
LOG=d2_safeguards; run "Part D: safeguards"        assignment/test_agent_safeguards.py
echo; [ -f evidence/failures.txt ] && cat evidence/failures.txt || echo "All parts ran. See evidence/"
