# --- Imports ---
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ingest import load_and_redact_file
from app.rag_graph import _format_context


# --- Markdown Chunking ---
def _chunks(tmp_path: Path, body: str, name: str = "spec.md") -> list[str]:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    documents, _, _ = load_and_redact_file(path)
    return [doc.page_content for doc in documents]


def test_title_only_section_is_merged_and_every_chunk_names_its_document(tmp_path: Path) -> None:
    chunks = _chunks(tmp_path, "# Legacy Spec\n\n## Endpoints\nValid for 24 hours.\n\n## Mapping\nValid for 60 minutes.\n")

    assert len(chunks) == 2
    assert all(chunk.startswith("# Legacy Spec") for chunk in chunks)
    assert "24 hours" in chunks[0]
    assert "60 minutes" in chunks[1]


def test_document_with_only_headings_is_still_indexed(tmp_path: Path) -> None:
    assert _chunks(tmp_path, "# Title\n\n## Empty Section\n") == ["# Title\n## Empty Section"]


def test_title_is_redacted_before_it_is_repeated(tmp_path: Path) -> None:
    chunks = _chunks(tmp_path, "# Owner ops@example.com\n\n## One\nFirst.\n\n## Two\nSecond.\n")

    assert len(chunks) == 2
    assert all("ops@example.com" not in chunk for chunk in chunks)


def test_plain_text_files_are_not_prefixed(tmp_path: Path) -> None:
    assert _chunks(tmp_path, "# not a markdown title\nbody", name="notes.txt") == ["# not a markdown title\nbody"]


def test_section_names_are_redacted_in_metadata(tmp_path: Path) -> None:
    path = tmp_path / "spec.md"
    path.write_text("# Spec\n\n## Escalate to ops@example.com\nCall them.\n", encoding="utf-8")
    documents, _, _ = load_and_redact_file(path)

    assert documents
    assert all("ops@example.com" not in doc.metadata["section"] for doc in documents)


def test_empty_markdown_file_yields_no_chunks(tmp_path: Path) -> None:
    assert _chunks(tmp_path, "") == []


def test_subheading_containing_the_title_still_gets_the_prefix(tmp_path: Path) -> None:
    chunks = _chunks(tmp_path, "# Rollback\n\nintro\n\n## Rollback triggers\nif 5xx\n")

    assert all("# Rollback" in chunk.splitlines() for chunk in chunks)


def test_byte_order_mark_does_not_disable_the_title(tmp_path: Path) -> None:
    chunks = _chunks(tmp_path, "\ufeff# Title\n\n## One\nbody\n\n## Two\nmore\n")

    assert all(chunk.startswith("# Title") for chunk in chunks)


def test_citation_snippet_skips_the_leading_headings(tmp_path: Path) -> None:
    path = tmp_path / "spec.md"
    path.write_text("# Spec\n\n## Endpoints\n- login returns a token.\n", encoding="utf-8")
    documents, _, _ = load_and_redact_file(path)

    context, citations = _format_context(documents)

    assert citations[0]["snippet"] == "- login returns a token."
    assert "# Spec" in context
