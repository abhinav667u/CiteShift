# --- Imports ---
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.main import app
from app.pii_guard import redact_pii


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
