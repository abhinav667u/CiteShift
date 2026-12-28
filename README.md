# MigraGuard — Governed RAG Migration & Test-Case Copilot

A lightweight, enterprise-ready RAG microservice that ingests legacy API specs, SOPs, and migration docs, redacts sensitive PII before indexing, answers questions with inline citations, and auto-generates QA test cases.

Built with **FastAPI**, **LangChain**, **ChromaDB**, **Hugging Face Embeddings**, **JWT OAuth2**, **Gradio**, and **Docker Compose**.

## Architecture

```text
Docs / Webhook (POST /webhooks/doc-updated)
        │
        ▼
  PII Scrubber (app/pii_guard.py)
        │
        ▼
  LangChain Splitter + HF Embeddings (BAAI/bge-small-en-v1.5)
        │
        ▼
  ChromaDB (persistent volume)
        │
        ▼
  FastAPI + JWT Auth (POST /query) ──► LangChain Retriever + LLM (Gemini / Ollama)
                                              │
                                              ├──► Cited Answer
                                              └──► Structured QA Test Cases (JSON / CSV)
```

## Key Features

- **Pre-Index PII Guard:** Redacts emails, phone numbers, and API keys before embedding or sending text to an LLM.
- **Citation Verification Guardrail:** Validates every inline `[source#chunk_id]` reference against retrieved chunks and flags any unverified citations.
- **Pluggable LLM Provider:** Switch between `gemini` (cloud API) and `ollama` (local offline inference) via `.env`.
- **OAuth2 / JWT + Webhooks:** Bearer token protection for `/documents`, `/ingest`, and `/query`, plus `X-Webhook-Secret` validation for `/webhooks/doc-updated`.
- **Gradio UI:** Upload docs, browse indexed documents, ask cited questions with guardrail status, inspect redacted snippets, and export generated test cases as CSV.
- **Evaluation Script:** `eval/run_eval.py` reports `hit_rate@3`, `avg_latency_ms`, and `p95_latency_ms` using Pandas and NumPy.

## Quickstart (Docker)

1. Copy `.env.example` to `.env` and fill in your values:
   ```bash
   cp .env.example .env
   ```
   `DEMO_USER` and `DEMO_PASS` from `.env` are passed to both the API and the UI (defaults: `admin` / `migraguard-demo`). The UI pre-fills them in its **API Credentials** accordion, so it is published on `127.0.0.1` only. Do not expose port `7860` to a network.
2. Start the API and Gradio UI:
   ```bash
   docker compose up --build
   ```
3. Open:
   - **FastAPI Docs:** `http://localhost:8000/docs`
   - **Gradio UI:** `http://localhost:7860`

## Evaluation

Run the golden Q&A benchmark after ingesting `sample_docs/`:

```bash
python eval/run_eval.py
```

| Metric | Value |
|---|---|
| `hit_rate@3` | `1.000` (10/10 on `sample_docs/` golden set) |
| `avg_latency_ms` | `16.69` |
| `p95_latency_ms` | `32.37` |

## Team & Workflow

- **Abhinav (`abhinav667u`):** PII guard, LangChain + ChromaDB ingestion, RAG + test-case generation chain, Pandas/NumPy eval.
- **Likith (`Likhit37`):** FastAPI routes, JWT OAuth2 auth, webhook endpoint, Gradio UI, Docker setup, pytest suite.
