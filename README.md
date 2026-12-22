# Production Agentic Hybrid RAG Assistant (`UZ / RU / EN`)

[![CI](https://github.com/Azizbek-Abdulla/Production-RAG-application/actions/workflows/ci.yml/badge.svg)](https://github.com/Azizbek-Abdulla/Production-RAG-application/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)
![RAGAS Faithfulness](https://img.shields.io/badge/RAGAS%20Faithfulness-96.7%25-brightgreen.svg)

![System Architecture](assets/architecture.png)

A production-deployed **Agentic Retrieval-Augmented Generation (RAG)** system built with **FastAPI**, **LangGraph**, **Qdrant**, **Hybrid Search (Dense BGE-M3 + Sparse BM25 + RRF)**, and **Cross-Encoder Reranking**. Designed to answer complex, multi-page questions across **Uzbek, Russian, and English** documents with verifiable page citations, out-of-scope abstention guardrails, tool calling (`Tavily` / `DuckDuckGo` web search, `Notion` sync, safe AST `calculator`), and automated **RAGAS** evaluation.

> **Live Demo:** **[https://hybrid-rag.duckdns.org](https://hybrid-rag.duckdns.org)** *(Deployed on AWS EC2 `t3.micro` behind Nginx + Let's Encrypt HTTPS, featuring a 4-query guest sandbox and pre-indexed 42-page knowledge base)*  
> **Interactive API Docs:** **[https://hybrid-rag.duckdns.org/docs](https://hybrid-rag.duckdns.org/docs)**

---

## Contents

* [The Problem](#-the-problem)
* [RAGAS Evaluation & Root-Cause Progression](#-ragas-evaluation--root-cause-progression)
* [System Architecture](#-system-architecture)
* [Stack](#stack)
* [Quick Start](#-quick-start-local-development)
* [API Reference](#-api-reference)

---

## 🎯 The Problem

Standard "chat-with-a-PDF" prototypes fail on real multilingual knowledge bases—especially in Central Asian enterprise environments where users query English or Russian source documents in **Uzbek**, ask questions spanning multiple non-adjacent pages, or ask out-of-scope traps:

* **Cross-Lingual Vocabulary Mismatch:** Pure keyword search (`BM25`) fails when an Uzbek query searches for concepts written in English or Russian, while pure dense search misses exact dates, entity names, and numbers.
* **Context Noise & Hallucination:** Passing unranked top-K chunks to an LLM causes answers to blend unrelated sections or fabricate plausible-sounding answers when the PDF does not contain the answer.
* **Cloud Memory Constraints:** Loading local 2 GB embedding and cross-encoder models crashes lightweight cloud instances (`AWS EC2 t3.micro`, 1 GiB RAM).

This project solves all three through **evidence-driven iteration, automated RAGAS ablations, and hybrid cloud/local execution routing**.

---

## 📊 RAGAS Evaluation & Root-Cause Progression

Evaluated on a **30-question cross-lingual golden dataset** (`eval/dataset.jsonl`) spanning **Uzbek (~15), Russian (~8), and English (~7)** queries across **Simple (single-page)**, **Middle (2–3 pages)**, and **Hard (multi-section synthesis)** tasks. Every architectural change is traced to a specific failure mode:

| Architecture Iteration | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Avg Latency | Batch Cost (30 Qs) | Root Cause Addressed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline (`full_api`)** — Dense retrieval + API LLM | 0.849 | 0.615 | 0.901 | 0.936 | 12.17s | — | High latency & unranked noisy chunks causing hallucinations |
| **2. Open-Source Hybrid (`hybrid_oss_v2`)** — BGE-M3 + BM25 | 0.829 | 0.700 | 0.854 | 0.892 | 17.66s | `$0.000` | Eliminated vendor lock-in; improved cross-lingual relevancy (+8.5%) |
| **3. Production Budget (`hybrid_bge_cohere_v2`)** — Hybrid + Cohere Rerank | 0.929 | 0.781 | 0.897 | 0.839 | 16.15s | **`$0.011`** | Cross-encoder reranking filtered noisy chunks (+10.0% faithfulness) |
| **4. Production Flagship (`hybrid_bge_cohere_v3_gpt41`)** — Hybrid + Cohere + GPT-4.1 | 0.967 | 0.771 *(0.801 in v3.1)* | **0.986** | 0.917 | **6.57s** | `$0.163` | Stronger multi-page synthesis + citation cleanup (**2x faster**) |
| **5. Live Cloud (`hybrid_openai_cohere_live`)** — OpenAI + BM25 + Cohere v3.5 | **0.969** | **0.828** | 0.953 | **0.947** | 7.02s | `$0.204` | Lean 1536-dim API setup for `t3.micro` (+3.0% recall) |

### Evaluation Highlights & Guardrails

* **Adversarial Refusal Verification (`hybrid_bge_cohere_refusal_check_ragas.json`):** Tested separately on out-of-scope questions to verify the agent abstains cleanly (*"Information not found in the provided document"*) instead of hallucinating.
* **Judge Alignment & Citation Normalization:** Stripped trailing `[Source]` citation footers prior to RAGAS scoring so strict provenance tags do not artificially penalize semantic similarity metrics.
* **Why Answer Relevancy Sits at ~0.77–0.80:** Half of the golden dataset queries an English PDF in **Uzbek**, where RAGAS reverse-question cosine similarity naturally incurs ~10–15% cross-lingual embedding distance alongside cautious, strictly grounded phrasing.

---

## 🧱 System Architecture

```text
┌───────────────────────────────────────────────────────────────┐
│               Web Interface (ui/index.html)                   │
│   PDF Upload • Trilingual Chat • Citation Cards • Quota Bar   │
└────────────────────────┬──────────────────────────────────────┘
                         │  HTTPS (Nginx + Certbot)
┌────────────────────────▼──────────────────────────────────────┐
│                   FastAPI Backend (app/main.py)               │
│   / (UI) • /health • /api/demo/* (Rate-Limited) • /api/v1/*   │
└────────────────────────┬──────────────────────────────────────┘
                         │  app/services.py
┌────────────────────────▼──────────────────────────────────────┐
│               LangGraph Workflow (agent/graph.py)             │
│                                                               │
│    START ─► classify ─► [retrieve] ─► agent ◄─► tools ─► end  │
└───────┬────────────────────────────────┬──────────────────────┘
        │ Hybrid Retrieval               │ Agent Tools
┌───────▼─────────────────────┐   ┌──────▼──────────────────────┐
│ rag/                        │   │ tools/                      │
│ • chunker.py (PyMuPDF)      │   │ • web_search.py (Tavily/DDG)│
│ • embeddings.py (BGE-M3)    │   │ • notion_tool.py (Notion)   │
│ • retriever.py (Dense+BM25) │   │ • calculator.py (AST eval)  │
│ • reranker.py (Cohere/OSS)  │   └─────────────────────────────┘
└───────┬─────────────────────┘
        │
┌───────▼───────────────────────────────────────────────────────┐
│ database/   Qdrant Vector Store + SQLite Conversation Memory  │
└───────────────────────────────────────────────────────────────┘
```

### 🧠 Key Engineering Decisions

1. **Reciprocal Rank Fusion (RRF) Over Score Normalization:** Dense cosine similarity scores ([0, 1]) and sparse BM25 lexical scores ([0, ∞)) follow incompatible statistical distributions. Instead of fragile min-max weight tuning, `rag/retriever.py` fuses rankings via score(d) = sum(1 / (k + rank_i(d))), combining multilingual semantic recall (`BAAI/bge-m3`) with exact entity/date precision (`Qdrant/bm25`).
2. **Two-Stage Retrieval + Cross-Encoder Reranking:** Bi-encoders embed queries and chunks independently for fast vector search, but miss fine-grained token interactions. Retrieving a broad candidate pool first and rescoring query-chunk pairs jointly with a cross-encoder (Cohere / `bge-reranker`) pushed Context Precision from 85.4% to 98.6% without slowing down initial search.
3. **LangGraph Conditional Routing & Safe Tool Execution:** Rather than a rigid linear chain, `agent/graph.py` classifies intent first—routing document questions through hybrid retrieval while routing live queries to Tavily/DuckDuckGo, math expressions to a sandboxed AST evaluator (preventing `eval()` code injection), and study summaries to the Notion API.
4. **Constrained-Server Optimization (AWS EC2 `t3.micro`, 1 GiB RAM):** To run reliably on a 1 GiB RAM cloud VM without OOM crashes:
   * Heavy local PyTorch/FlagEmbedding imports are guarded behind `TYPE_CHECKING` and lazy function-level imports (`rag/embeddings.py`, `rag/reranker.py`), keeping production RAM usage under 200 MB.
   * Document parsing uses C-backed PyMuPDF (`fitz`) with a `threading.Semaphore(2)` upload lock and per-guest query quotas on `/api/demo/*`.
5. **Configurable Cost-to-Quality Routing:** Via `.env` (`MODEL_BACKEND`, `EMBEDDING_BACKEND`, `RERANKER_PROVIDER`), teams can switch between a $0.37 / 1,000 queries budget configuration (92.9% faithfulness), a $5.43 / 1,000 queries high-precision configuration (96.7% faithfulness), or an air-gapped open-source mode (`hybrid_oss_v2`) with zero code changes.

---

## 🔭 What I Would Improve Next

1. **Query Decomposition for Multi-Hop Analytical Questions:** Complex questions comparing events across distant chapters currently run a single retrieval pass. Adding a query-planner node to decompose multi-hop queries into atomic sub-queries would push Context Recall from 91.7% toward 97%+.
2. **Managed Redis & PostgreSQL (`pgvector`) Migration:** Moving SQLite session state (`database/memory.py`) and in-memory rate-limit counters to managed Redis + PostgreSQL would allow horizontal scaling across multiple FastAPI workers/containers.
3. **Token-by-Token SSE Streaming:** Adding a `GET /api/v1/stream` Server-Sent Events endpoint to stream tokens incrementally to `ui/index.html`, cutting perceived time-to-first-token (TTFT) below 800ms.
4. **Expanded 100+ Question Domain Benchmark:** Expanding `eval/dataset.jsonl` from 30 to 100+ questions across financial contracts, regulatory filings, and technical manuals to tighten statistical confidence intervals.

---

## 📁 Project Structure

```text
Production-RAG-application/
├── app/
│   ├── main.py              # FastAPI application & route definitions
│   └── services.py          # Business logic & service orchestration
├── agent/
│   └── graph.py             # LangGraph agent workflow execution
├── rag/
│   ├── chunker.py           # Document processing with PyMuPDF
│   ├── embeddings.py        # Dense embeddings (BGE-M3)
│   ├── retriever.py         # Hybrid Dense + Sparse (BM25) search with RRF
│   └── reranker.py          # Cross-encoder reranking (Cohere/OSS)
├── tools/
│   ├── web_search.py        # Web search tool (Tavily / DuckDuckGo)
│   ├── notion_tool.py       # Notion sync tool integration
│   └── calculator.py        # Safe AST math expression calculator
├── database/
│   ├── vector_store.py      # Qdrant vector store connection & indexing
│   └── memory.py            # SQLite chat session & memory management
├── eval/
│   ├── dataset.jsonl        # Golden dataset (30 cross-lingual test questions)
│   ├── run_benchmark.py     # Latency, memory, and cost benchmarker
│   └── run_ragas.py         # Automated RAGAS metric evaluator
├── ui/
│   └── index.html           # Web interface frontend
├── .env.example             # Template for environment configuration
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## Stack

| Layer | Technology | Why |
| :--- | :--- | :--- |
| API | FastAPI + uvicorn | async-native, OpenAPI + guest demo UI |
| Orchestration | LangGraph | conditional routing, tool calling, per-node traces |
| Parsing | PyMuPDF (`fitz`) | C-backed fast PDF parsing under 1 GiB RAM |
| Embeddings | `BAAI/bge-m3` (1024-dim) | multilingual UZ/RU/EN dense + sparse vectors |
| Keyword search | `Qdrant/bm25` (fastembed) | exact entity, date, and number recall |
| Reranker | Cohere Rerank / BGE-reranker | filters noisy chunks; 98.6% context precision |
| Vector DB | Qdrant Cloud | managed HNSW + RRF without EC2 RAM bloat |
| LLM (generation) | GPT-4.1 / Qwen / API | multi-page synthesis with inline `[C1]` citations |
| LLM (eval judge) | GPT-4.1 / GPT-4o-mini | RAGAS faithfulness, relevancy, precision, recall |
| Memory | SQLite (WAL) | persistent session history on `t3.micro` |
| Tracing | Langfuse | per-node spans, latency & token telemetry |
| Edge / Proxy | Nginx + Certbot | HTTPS reverse proxy at `hybrid-rag.duckdns.org` |
| Security | `X-API-Key` + Guest Quota | rate limits, AST calculator, XSS escaping |

---

## 🚀 Quick Start (Local Development)

```bash
# 1. Clone repository
git clone https://github.com/Azizbek-Abdulla/Production-RAG-application.git
cd Production-RAG-application

# 2. Create virtual environment & install dependencies
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Fill in your API keys (OPENAI_API_KEY / SILICONFLOW_API_KEY / COHERE_API_KEY / QDRANT_URL)

# 4. Run FastAPI server (serves both UI at / and Swagger at /docs)
uvicorn app.main:app --reload
```

### Run Tests & Evaluation

```bash
# Lint & unit/API tests
ruff check . && pytest -q

# Run latency/cost benchmark & RAGAS evaluation
python eval/run_benchmark.py --run-name hybrid_bge_cohere_v3_gpt41
python eval/run_ragas.py --input eval/results/hybrid_bge_cohere_v3_gpt41.json
```

---

## 📡 API Reference

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| **GET** | `/` | Public | Web interface (`ui/index.html`) |
| **GET** | `/health` | Public | API & Qdrant connection health probe |
| **POST** | `/api/demo/sessions/{session_id}/messages` | Rate-limited | Public guest chat endpoint (4-query demo quota) |
| **POST** | `/api/demo/documents` | Rate-limited | Public guest PDF upload & indexing |
| **POST** | `/api/v1/documents` | `X-API-Key` | Upload and index a PDF document |
| **POST** | `/api/v1/sessions/{session_id}/messages` | `X-API-Key` | Send query to LangGraph RAG agent |
| **GET** | `/api/v1/sessions/{session_id}/messages` | `X-API-Key` | Retrieve conversation history |
| **DELETE** | `/api/v1/sessions/{session_id}/messages` | `X-API-Key` | Clear session conversation history |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.