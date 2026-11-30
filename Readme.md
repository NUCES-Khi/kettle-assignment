# Wandering Kettle – MCP-Based RAG AI Assistant

An intelligent document-based question-answering system built using **Retrieval-Augmented Generation (RAG), Model Context Protocol (MCP), ChromaDB, and a local Large Language Model (LLM)**.

Wandering Kettle is a fictional café used to demonstrate how an AI assistant can retrieve information from a collection of documents, understand user questions, and generate relevant answers using an LLM.

The project extends a basic MCP and RAG implementation with improved document chunking, metadata-based retrieval, answer safeguards, and a ReAct-based agent.

---

## Project Overview

The Wandering Kettle AI Assistant allows users to ask questions about a café using its available documents. Instead of relying entirely on the knowledge stored in an LLM, the system retrieves relevant information from a local vector database and uses it to generate answers.

The project explores how MCP connects AI applications with external tools and how RAG improves the accuracy and relevance of LLM responses.

**Main objectives:**

- Understand and implement the Model Context Protocol (MCP).
- Build a document-based retrieval system using ChromaDB.
- Improve retrieval through section-based document chunking.
- Generate answers using a local LLM through Ollama.
- Add safeguards to handle unsupported questions and retrieval errors.
- Implement a ReAct agent that can decide when and how to use available tools.

---

## Key Features

### 1. Document Processing and Improved Chunking

The original implementation stores entire documents as individual items. This project improves the retrieval process by dividing documents into smaller, meaningful sections.

Improvements include:
- Section-based document chunking.
- Metadata attached to individual chunks.
- More focused retrieval of relevant information.
- Comparison between the original and improved retrieval approaches.

### 2. Vector Database and Semantic Search

ChromaDB is used to store document embeddings and perform similarity-based searches.

The system uses the `intfloat/multilingual-e5-small` embedding model to convert text into vector representations.

This allows users to ask questions using different wording and retrieve relevant information without relying only on exact keyword matches.

### 3. RAG-Based Question Answering

The RAG pipeline combines document retrieval with an LLM.

The process follows these steps:

1. The user submits a question.
2. The system searches ChromaDB for relevant document chunks.
3. Retrieved information is passed to the LLM as context.
4. The LLM generates an answer based on the retrieved information.
5. Safeguards help handle cases where sufficient supporting information is unavailable.

### 4. ReAct-Based AI Agent

A ReAct agent is implemented to combine reasoning and tool usage.

The agent can:
- Interpret the user's question.
- Decide whether document retrieval is needed.
- Select and execute the available search tool.
- Use retrieved information to formulate an answer.
- Handle tool errors and limit execution steps.

### 5. Error Handling and Safeguards

The project also includes demonstrations and tests for handling situations such as:
- Missing or insufficient retrieval results.
- Tool execution errors.
- Unsupported questions.
- Excessive agent execution steps.

---

## System Architecture

The overall system follows this workflow:

```text
              User Question
                    |
                    v
              RAG / AI Agent
                    |
                    v
             MCP Client
                    |
                    v
              MCP Server
                    |
                    v
           Document Search Tool
                    |
                    v
                ChromaDB
                    |
                    v
          Retrieved Document Chunks
                    |
                    v
              Local LLM
                Ollama
                    |
                    v
             Generated Answer
                    |
                    v
                  User
```

---

## Project Structure

```text
Wandering-Kettle/
│
├── data/
│   └── documents/
│       ├── allergens.txt
│       ├── faq.txt
│       ├── hours_access.txt
│       ├── menu_drinks.txt
│       ├── menu_food.txt
│       ├── staff_handbook.txt
│       └── story.txt
│
├── src/
│   └── server/
│       ├── chunking.py
│       └── indexer.py
│
├── steps/
│   ├── 01_chromadb.py
│   ├── 02_mcp_raw.py
│   ├── 03_mcp_sdk.py
│   └── 04_rag.py
│
├── assignment/
│   ├── part_a_compare.py
│   ├── part_c_rag.py
│   ├── part_d_react.py
│   ├── llm.py
│   ├── mcp_common.py
│   └── test_agent_safeguards.py
│
├── main.py
├── run_all.sh
├── docker-compose.yml
└── README.md
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11+ | Main programming language |
| MCP Python SDK | Communication between clients and tools |
| JSON-RPC | MCP message communication |
| ChromaDB | Vector database and semantic search |
| Sentence Transformers | Text embeddings |
| multilingual-e5-small | Multilingual embedding model |
| Ollama | Running the local LLM |
| Qwen3 1.7B | Local language model |
| Docker | Containerized development environment |
| uv | Python package and dependency management |

---

## Installation and Setup

### Prerequisites

- Python 3.11 or newer
- Docker Desktop
- Git
- Sufficient RAM and disk space for the local LLM

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Wandering-Kettle
```

### 2. Start Docker Containers

Make sure Docker Desktop is running.

```bash
docker compose up -d --build
```

### 3. Download the Local LLM

Download the Qwen3 1.7B model inside the Ollama container:

```bash
docker compose exec ollama ollama pull qwen3:1.7b
```

###
