# --- Imports ---
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ingest import delete_document
from app.main import app
from app.pii_guard import redact_pii
from app.rag_graph import verify_citations


# --- Fixtures & Helpers ---
client = TestClient(app)


def _issue_token(username: str = "admin", password: str = "test-pass") -> str:
    response = client.post(
        "/token",
        data={"username": username, "password": password},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    return body["access_token"]


# --- PII Guard Tests ---
def test_pii_redaction_masks_sensitive_values() -> None:
    sample = (
        "Contact ops@example.com or call +1-415-555-0199. "
        "Use api_key=mg_demo_9f8e7d6c5b4a3210 and Bearer mg_demo_token_abcdef123456. "
        "Release version 2027-06-30 remains visible."
    )
    result = redact_pii(sample)
    assert "ops@example.com" not in result.text
    assert "+1-415-555-0199" not in result.text
    assert "mg_demo_9f8e7d6c5b4a3210" not in result.text
    assert "mg_demo_token_abcdef123456" not in result.text
    assert "[REDACTED_EMAIL]" in result.text
    assert "[REDACTED_PHONE]" in result.text
    assert "[REDACTED_API_KEY]" in result.text
    assert "[REDACTED_TOKEN]" in result.text
    assert "2027-06-30" in result.text
    assert result.total_redactions >= 4


def test_pii_redaction_preserves_plain_prose() -> None:
    sample = "password: required for legacy /v1/login with 60 requests per minute."
    result = redact_pii(sample)
    assert result.text == sample
    assert result.total_redactions == 0


# --- Auth & Route Tests ---
def test_token_rejects_invalid_credentials(monkeypatch: Any) -> None:
    monkeypatch.setenv("DEMO_USER", "admin")
    monkeypatch.setenv("DEMO_PASS", "test-pass")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")

    response = client.post("/token", data={"username": "admin", "password": "wrong"})
    assert response.status_code == 401


def test_query_requires_valid_jwt(monkeypatch: Any) -> None:
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")

    missing = client.post("/query", json={"question": "What is the TTL?"})
    assert missing.status_code == 401

    invalid = client.post(
        "/query",
        json={"question": "What is the TTL?"},
        headers={"Authorization": "Bearer not-a-valid-jwt"},
    )
    assert invalid.status_code == 401


def test_query_succeeds_with_valid_jwt(monkeypatch: Any) -> None:
    monkeypatch.setenv("DEMO_USER", "admin")
    monkeypatch.setenv("DEMO_PASS", "test-pass")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")

    fake_response = {
        "answer": "Session TTL is 24 hours [legacy_auth_api.md#c1].",
        "citations": [
            {
                "id": "legacy_auth_api.md#c1",
                "source": "legacy_auth_api.md",
                "section": "Endpoints",
                "doc_type": "api_spec",
                "snippet": "Session token valid for 24 hours.",
            }
        ],
        "test_cases": [
            {
                "test_id": "TC-001",
                "scenario": "Verify v1 token expires after 24 hours",
                "expected_result": "Expired token returns HTTP 401",
                "risk_level": "High",
            }
        ],
        "query_redactions": 0,
    }
    monkeypatch.setattr("app.main.run_rag_pipeline", lambda **kwargs: fake_response)

    token = _issue_token()
    response = client.post(
        "/query",
        json={"question": "What is the token TTL?"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert response.json()["test_cases"][0]["test_id"] == "TC-001"


# --- Webhook Tests ---
def test_webhook_rejects_missing_or_wrong_secret(monkeypatch: Any) -> None:
    monkeypatch.setenv("WEBHOOK_SECRET", "hook-secret-123")

    missing = client.post("/webhooks/doc-updated", json={"filename": "migration_sop.md"})
    assert missing.status_code == 401

    wrong = client.post(
        "/webhooks/doc-updated",
        json={"filename": "migration_sop.md"},
        headers={"X-Webhook-Secret": "bad-secret"},
    )
    assert wrong.status_code == 401


def test_webhook_reindexes_valid_doc(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("WEBHOOK_SECRET", "hook-secret-123")
    monkeypatch.setenv("SAMPLE_DOCS_DIR", str(tmp_path))

    sample_file = tmp_path / "migration_sop.md"
    sample_file.write_text("# Migration SOP\nDual-write for 14 days.", encoding="utf-8")

    monkeypatch.setattr(
        "app.main.ingest_file",
        lambda **kwargs: {
            "source": kwargs["source_name"],
            "chunks_indexed": 1,
            "redactions": {},
            "total_redactions": 0,
            "redacted_preview": "Dual-write for 14 days.",
        },
    )

    response = client.post(
        "/webhooks/doc-updated",
        json={"filename": "migration_sop.md", "doc_type": "sop", "version": "1.1"},
        headers={"X-Webhook-Secret": "hook-secret-123"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "reindexed"
    assert response.json()["source"] == "migration_sop.md"


def test_webhook_blocks_traversal_filename(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setenv("WEBHOOK_SECRET", "hook-secret-123")
    monkeypatch.setenv("SAMPLE_DOCS_DIR", str(tmp_path))

    response = client.post(
        "/webhooks/doc-updated",
        json={"filename": "../../etc/passwd"},
        headers={"X-Webhook-Secret": "hook-secret-123"},
    )
    assert response.status_code == 404


# --- Citation Guardrail & Ingest Route Tests ---
def test_citation_guardrail_flags_unverified_ids() -> None:
    citations = [{"id": "legacy_auth_api.md#c1"}]
    passed = verify_citations("TTL is 24h [legacy_auth_api.md#c1].", citations)
    assert passed["citation_guardrail_passed"] is True
    assert passed["verified_citations"] == ["legacy_auth_api.md#c1"]
    assert passed["unverified_citations"] == []

    flagged = verify_citations(
        "TTL is 24h [legacy_auth_api.md#c1] and [made_up.md#c9].",
        citations,
    )
    assert flagged["citation_guardrail_passed"] is False
    assert flagged["unverified_citations"] == ["made_up.md#c9"]


def test_documents_endpoint_requires_jwt_and_lists_sources(monkeypatch: Any) -> None:
    monkeypatch.setenv("DEMO_USER", "admin")
    monkeypatch.setenv("DEMO_PASS", "test-pass")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")

    unauth = client.get("/documents")
    assert unauth.status_code == 401

    monkeypatch.setattr(
        "app.main.list_documents",
        lambda: [
            {
                "source": "legacy_auth_api.md",
                "doc_type": "api_spec",
                "version": "1.0",
                "chunks": 3,
                "redacted_count": 4,
            }
        ],
    )
    token = _issue_token()
    response = client.get("/documents", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["documents"][0]["source"] == "legacy_auth_api.md"


def test_ingest_rejects_unsupported_extension_and_accepts_md(monkeypatch: Any) -> None:
    monkeypatch.setenv("DEMO_USER", "admin")
    monkeypatch.setenv("DEMO_PASS", "test-pass")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")
    monkeypatch.setattr(
        "app.main.ingest_file",
        lambda **kwargs: {
            "source": kwargs["source_name"],
            "chunks_indexed": 1,
            "redactions": {"email": 1},
            "total_redactions": 1,
            "redacted_preview": "Contact [REDACTED_EMAIL]",
        },
    )

    token = _issue_token()
    headers = {"Authorization": f"Bearer {token}"}

    bad = client.post(
        "/ingest",
        headers=headers,
        files={"file": ("malware.exe", b"nope", "application/octet-stream")},
    )
    assert bad.status_code == 400

    good = client.post(
        "/ingest",
        headers=headers,
        files={"file": ("notes.md", b"Contact a@example.com", "text/markdown")},
        data={"doc_type": "sop", "version": "1.0"},
    )
    assert good.status_code == 200
    assert good.json()["source"] == "notes.md"
    assert good.json()["total_redactions"] == 1


# --- Delete Document Tests ---
def test_delete_document_requires_jwt(monkeypatch: Any) -> None:
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")
    deleted: list[str] = []
    monkeypatch.setattr("app.main.delete_document", deleted.append)

    missing = client.delete("/documents/migration_sop.md")
    assert missing.status_code == 401

    invalid = client.delete(
        "/documents/migration_sop.md",
        headers={"Authorization": "Bearer not-a-valid-jwt"},
    )
    assert invalid.status_code == 401
    assert deleted == []


def test_delete_document_returns_200_then_404(monkeypatch: Any) -> None:
    monkeypatch.setenv("DEMO_USER", "admin")
    monkeypatch.setenv("DEMO_PASS", "test-pass")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")
    index = {"migration sop.md": 5}
    monkeypatch.setattr("app.main.delete_document", lambda source: index.pop(source, 0))

    headers = {"Authorization": f"Bearer {_issue_token()}"}

    found = client.delete("/documents/migration%20sop.md", headers=headers)
    assert found.status_code == 200
    assert found.json() == {"status": "deleted", "source": "migration sop.md", "chunks_removed": 5}

    gone = client.delete("/documents/migration%20sop.md", headers=headers)
    assert gone.status_code == 404


def test_delete_document_removes_only_matching_ids(monkeypatch: Any) -> None:
    class FakeStore:
        def __init__(self) -> None:
            self.rows = {"a.md::c1": "a.md", "a.md::c2": "a.md", "b.md::c1": "b.md"}

        def get(self, where: dict[str, str]) -> dict[str, list[str]]:
            return {"ids": [key for key, source in self.rows.items() if source == where["source"]]}

        def delete(self, ids: list[str]) -> None:
            for key in ids:
                del self.rows[key]

    store = FakeStore()
    monkeypatch.setattr("app.ingest.get_vectorstore", lambda: store)

    assert delete_document("a.md") == 2
    assert list(store.rows) == ["b.md::c1"]
    assert delete_document("a.md") == 0


def test_delete_document_returns_503_on_store_error(monkeypatch: Any) -> None:
    monkeypatch.setenv("DEMO_USER", "admin")
    monkeypatch.setenv("DEMO_PASS", "test-pass")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key-with-length")

    def fail(_source: str) -> int:
        raise RuntimeError("chroma offline")

    monkeypatch.setattr("app.main.delete_document", fail)
    headers = {"Authorization": f"Bearer {_issue_token()}"}

    response = client.delete("/documents/migration_sop.md", headers=headers)
    assert response.status_code == 503
    assert "chroma offline" in response.json()["detail"]
