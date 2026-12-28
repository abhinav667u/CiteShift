# MigraGuard — Governed RAG Migration & Test-Case Copilot

![MigraGuard demo: ingest a spec, see PII redacted, get a cited answer that passes the citation guardrail, export test cases as CSV](docs/demo.gif)

*Recorded against the running stack with a real LLM. Waiting time is trimmed.*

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

## API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | None | Liveness check |
| `POST` | `/token` | Username and password (form data) | Issues a JWT bearer token, valid for 60 minutes by default |
| `GET` | `/documents` | Bearer token | Lists indexed documents with chunk and redaction counts |
| `DELETE` | `/documents/{source}` | Bearer token | Removes every chunk of one document; `404` if it is not indexed |
| `POST` | `/ingest` | Bearer token | Uploads a `.md`, `.txt`, `.json`, or `.pdf` file with `doc_type` and `version` |
| `POST` | `/query` | Bearer token | Takes `question`, `top_k` (1 to 10, default 3), and optional `doc_type`; returns the answer, citations, test cases, and guardrail result |
| `POST` | `/webhooks/doc-updated` | `X-Webhook-Secret` header | Re-indexes a file that exists in `SAMPLE_DOCS_DIR` |

Interactive request forms for all of these are at `http://localhost:8000/docs`.

## Ollama Offline Quickstart

Run the LLM on your own machine, so no question or document text goes to a cloud API.

1. Install [Ollama](https://ollama.com/download) and pull the model:
   ```bash
   ollama pull qwen2.5:3b
   ```
2. Set these values in `.env`:
   ```bash
   LLM_PROVIDER=ollama
   OLLAMA_BASE_URL=http://host.docker.internal:11434
   OLLAMA_MODEL=qwen2.5:3b
   ```
3. Start the stack and index the sample docs:
   ```bash
   docker compose up --build -d
   docker compose exec api python -m app.ingest --dir ./sample_docs
   docker compose restart api
   ```
   The restart makes the running API reload the index that the command wrote. Uploading through the UI or `POST /ingest` does not need it.

The first build and the first ingest need internet access to download packages and the embedding model. The model is then cached in a Docker volume. Later, start the stack with `docker compose up -d` and no `--build`, because a build contacts image registries. To stop Hugging Face from checking for updates afterwards, add `HF_HUB_OFFLINE=1` to `.env` and recreate the containers.

On Linux, `host.docker.internal` is not defined by default. Add `extra_hosts: ["host.docker.internal:host-gateway"]` to the `api` service. Ollama must also listen beyond localhost: run `sudo systemctl edit ollama.service`, add `Environment="OLLAMA_HOST=0.0.0.0"` under `[Service]`, and restart the service. Block port `11434` from your network, since Ollama has no authentication.

## Running Tests

Inside the running API container:

```bash
docker compose exec api pytest -v
```

Or locally, with Python 3.11:

```bash
pip install -r requirements.txt
pytest -v
```

The tests need no LLM, API key, or running server.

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

## Design Trade-offs

The current stack is ChromaDB with local Hugging Face embeddings (`BAAI/bge-small-en-v1.5`). It was chosen so the project runs from one `docker compose up` with no database to provision.

| | ChromaDB + local embeddings (current) | PostgreSQL (pgvector) + Neo4j |
|---|---|---|
| Setup | Embedded in the API process, persisted to a Docker volume | Two extra services to run, migrate, and back up |
| Embedding cost | Free; runs on CPU, and no text leaves the machine to be embedded | Same embedding model can be reused |
| Query style | Top-K similarity search with metadata filters | SQL joins next to vector search, plus graph traversal |
| Multi-hop questions | Weak: "which services break if this v1 endpoint is removed?" needs links that similarity search does not follow | Strong: dependencies between services, endpoints, and documents can be stored and traversed |
| Scale | Suits a single API instance | Suits concurrent writers, replicas, and access control |

Move to pgvector and Neo4j when answers depend on relationships between documents rather than on the text of a few chunks. The places to change are `retrieve_chunks()`, `app/ingest.py`, and `eval/run_eval.py`, which reads the store directly.

With `LLM_PROVIDER=gemini`, the question and retrieved chunks are still sent to Google after PII redaction, and file names are sent as they are. Use Ollama if that is not acceptable.

## Team & Workflow

- **Abhinav (`abhinav667u`):** PII guard, LangChain + ChromaDB ingestion, RAG + test-case generation chain, Pandas/NumPy eval.
- **Likith (`Likhit37`):** FastAPI routes, JWT OAuth2 auth, webhook endpoint, Gradio UI, Docker setup, pytest suite.
