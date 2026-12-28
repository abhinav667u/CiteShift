# --- Imports ---
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import quote

import gradio as gr
import pandas as pd
import requests


# --- Configuration ---
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
DEFAULT_USER = os.getenv("DEMO_USER", "admin")
DEFAULT_PASS = os.getenv("DEMO_PASS", "migraguard-demo")
TEST_CASE_COLUMNS = ["test_id", "scenario", "expected_result", "risk_level"]


# --- API Helpers ---
def _get_token(username: str, password: str) -> str:
    response = requests.post(
        f"{API_BASE_URL}/token",
        data={"username": username, "password": password},
        timeout=15,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def _auth_headers(username: str, password: str) -> dict[str, str]:
    token = _get_token(username, password)
    return {"Authorization": f"Bearer {token}"}


def _format_citations(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return "No citations returned."
    blocks: list[str] = []
    for item in citations:
        blocks.append(
            f"**[{item['id']}]** ({item['doc_type']} | section: `{item['section']}`)\n\n"
            f"> {item['snippet']}"
        )
    return "\n\n---\n\n".join(blocks)


def _to_dataframe(test_cases: list[dict[str, Any]]) -> pd.DataFrame:
    if not test_cases:
        return pd.DataFrame(columns=TEST_CASE_COLUMNS)
    rows = [
        {col: str(item.get(col, "")) for col in TEST_CASE_COLUMNS}
        for item in test_cases
    ]
    return pd.DataFrame(rows, columns=TEST_CASE_COLUMNS)


# --- UI Handlers ---
def handle_upload(
    file_path: str | None,
    doc_type: str,
    version: str,
    username: str,
    password: str,
) -> tuple[str, str]:
    if not file_path:
        return "Please choose a document to upload.", ""
    path = Path(file_path)
    try:
        headers = _auth_headers(username, password)
        with path.open("rb") as handle:
            response = requests.post(
                f"{API_BASE_URL}/ingest",
                headers=headers,
                files={"file": (path.name, handle)},
                data={"doc_type": doc_type, "version": version},
                timeout=120,
            )
        response.raise_for_status()
        data = response.json()
        summary = (
            f"Indexed `{data['source']}` ({data['chunks_indexed']} chunks) | "
            f"PII redactions: `{data['total_redactions']}` {data['redactions']}"
        )
        return summary, data.get("redacted_preview", "")
    except Exception as exc:
        return f"Upload failed: {exc}", ""


def _format_guardrail(data: dict[str, Any]) -> str:
    verified = data.get("verified_citations", [])
    unverified = data.get("unverified_citations", [])
    passed = data.get("citation_guardrail_passed", False)
    if passed:
        return f"**Citation Guardrail:** PASS ({len(verified)} verified: `{', '.join(verified)}`)"
    if unverified:
        return f"**Citation Guardrail:** WARN (unverified citations: `{', '.join(unverified)}`)"
    return "**Citation Guardrail:** WARN (no inline citations matched retrieved chunks)"


def handle_list_documents(username: str, password: str) -> pd.DataFrame:
    columns = ["source", "doc_type", "version", "chunks", "redacted_count"]
    try:
        headers = _auth_headers(username, password)
        response = requests.get(f"{API_BASE_URL}/documents", headers=headers, timeout=15)
        response.raise_for_status()
        docs = response.json().get("documents", [])
        if not docs:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(docs, columns=columns)
    except Exception:
        return pd.DataFrame(columns=columns)


def handle_delete(
    source: str,
    username: str,
    password: str,
) -> tuple[str, Any]:
    name = source.strip()
    if not name:
        return "Enter the source name of the document to delete.", gr.update()
    else:
        try:
            headers = _auth_headers(username, password)
            response = requests.delete(
                f"{API_BASE_URL}/documents/{quote(name, safe='')}",
                headers=headers,
                timeout=30,
            )
            if response.status_code == 404:
                status = f"No indexed document named `{name}`."
            else:
                response.raise_for_status()
                status = f"Deleted `{name}` ({response.json()['chunks_removed']} chunks)."
        except Exception as exc:
            return f"Delete failed: {exc}", gr.update()
    return status, handle_list_documents(username, password)


def handle_query(
    question: str,
    doc_type_filter: str,
    top_k: int,
    username: str,
    password: str,
) -> tuple[str, str, str, list[dict[str, Any]], pd.DataFrame]:
    if not question.strip():
        return "Enter a migration question first.", "", "", [], _to_dataframe([])
    payload: dict[str, Any] = {"question": question.strip(), "top_k": int(top_k)}
    if doc_type_filter != "All":
        payload["doc_type"] = doc_type_filter
    try:
        headers = _auth_headers(username, password)
        response = requests.post(
            f"{API_BASE_URL}/query",
            headers=headers,
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        test_cases = data.get("test_cases", [])
        return (
            data.get("answer", ""),
            _format_guardrail(data),
            _format_citations(data.get("citations", [])),
            test_cases,
            _to_dataframe(test_cases),
        )
    except Exception as exc:
        return f"Query failed: {exc}", "", "", [], _to_dataframe([])


def handle_export_csv(test_cases: list[dict[str, Any]]) -> str | None:
    if not test_cases:
        return None
    df = _to_dataframe(test_cases)
    tmp = tempfile.NamedTemporaryFile(
        prefix="migraguard_test_cases_",
        suffix=".csv",
        delete=False,
    )
    tmp_path = tmp.name
    tmp.close()
    df.to_csv(tmp_path, index=False)
    return tmp_path


# --- Gradio Layout ---
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="MigraGuard — Governed RAG Copilot") as demo:
        test_cases_state = gr.State([])
        gr.Markdown("# MigraGuard — Governed RAG Migration & Test-Case Copilot")

        with gr.Accordion("API Credentials", open=False):
            with gr.Row():
                username_input = gr.Textbox(label="Username", value=DEFAULT_USER)
                password_input = gr.Textbox(
                    label="Password",
                    value=DEFAULT_PASS,
                    type="password",
                )

        with gr.Tabs():
            with gr.Tab("Upload & Ask"):
                with gr.Row():
                    with gr.Column(scale=1):
                        file_input = gr.File(
                            label="Upload Spec / SOP (.md, .txt, .json, .pdf)",
                            file_types=[".md", ".txt", ".json", ".pdf"],
                            type="filepath",
                        )
                        doc_type_input = gr.Dropdown(
                            label="Doc Type",
                            choices=["sop", "api_spec", "migration_plan", "general"],
                            value="sop",
                        )
                        version_input = gr.Textbox(label="Version", value="1.0")
                        upload_btn = gr.Button("Ingest Document", variant="primary")
                        ingest_status = gr.Markdown()
                        redacted_preview = gr.Textbox(
                            label="Redacted Snippet Preview",
                            lines=6,
                            interactive=False,
                        )
                        refresh_docs_btn = gr.Button("Refresh Indexed Docs")
                        indexed_docs_table = gr.Dataframe(
                            headers=["source", "doc_type", "version", "chunks", "redacted_count"],
                            datatype="str",
                            interactive=False,
                            label="Indexed Documents",
                        )
                        delete_source_input = gr.Textbox(
                            label="Source to Delete",
                            placeholder="legacy_auth_api.md",
                        )
                        delete_btn = gr.Button("Delete Document", variant="stop")
                        delete_status = gr.Markdown()

                    with gr.Column(scale=2):
                        question_input = gr.Textbox(
                            label="Migration Question",
                            placeholder="What are the rollback criteria and JWT token TTL changes?",
                            lines=2,
                        )
                        gr.Examples(
                            examples=[
                                ["What are the rollback criteria and how fast must traffic revert?"],
                                ["How does token TTL change from legacy Auth API v1 to OAuth2 v2?"],
                                ["What JWT signing algorithm replaces HS256 and how often do keys rotate?"],
                            ],
                            inputs=question_input,
                        )
                        with gr.Row():
                            filter_input = gr.Dropdown(
                                label="Filter Doc Type",
                                choices=["All", "sop", "api_spec", "migration_plan", "general"],
                                value="All",
                            )
                            topk_input = gr.Slider(
                                label="Top-K Chunks",
                                minimum=1,
                                maximum=6,
                                step=1,
                                value=3,
                            )
                        ask_btn = gr.Button("Ask MigraGuard", variant="primary")
                        answer_output = gr.Markdown(label="Grounded Answer")
                        guardrail_output = gr.Markdown(label="Citation Guardrail")
                        citations_output = gr.Markdown(label="Citations & Redacted Snippets")

            with gr.Tab("Export Test Cases"):
                gr.Markdown("Structured QA test cases generated from your latest query.")
                test_cases_table = gr.Dataframe(
                    headers=TEST_CASE_COLUMNS,
                    datatype="str",
                    interactive=False,
                )
                export_btn = gr.Button("Export CSV", variant="primary")
                csv_download = gr.File(label="Download CSV")

        upload_btn.click(
            fn=handle_upload,
            inputs=[file_input, doc_type_input, version_input, username_input, password_input],
            outputs=[ingest_status, redacted_preview],
        )
        refresh_docs_btn.click(
            fn=handle_list_documents,
            inputs=[username_input, password_input],
            outputs=[indexed_docs_table],
        )
        delete_btn.click(
            fn=handle_delete,
            inputs=[delete_source_input, username_input, password_input],
            outputs=[delete_status, indexed_docs_table],
        )
        ask_btn.click(
            fn=handle_query,
            inputs=[question_input, filter_input, topk_input, username_input, password_input],
            outputs=[
                answer_output,
                guardrail_output,
                citations_output,
                test_cases_state,
                test_cases_table,
            ],
        )
        export_btn.click(
            fn=handle_export_csv,
            inputs=[test_cases_state],
            outputs=[csv_download],
        )

    return demo


# --- Entrypoint ---
if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
    )
