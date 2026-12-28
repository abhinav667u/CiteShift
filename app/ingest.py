# --- Imports ---
import argparse
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.pii_guard import redact_pii


# --- Configuration ---
SUPPORTED_EXTENSIONS = {".md", ".txt", ".json", ".pdf"}
_embeddings_cache: HuggingFaceEmbeddings | None = None
_vectorstore_cache: Chroma | None = None


def get_chroma_dir() -> str:
    return os.getenv("CHROMA_DIR", "./chroma_db")


def get_collection_name() -> str:
    return os.getenv("CHROMA_COLLECTION", "migraguard_docs")


def get_embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")


# --- Vector Store Access ---
def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings_cache
    if _embeddings_cache is None:
        _embeddings_cache = HuggingFaceEmbeddings(
            model_name=get_embedding_model_name(),
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings_cache


def get_vectorstore() -> Chroma:
    global _vectorstore_cache
    if _vectorstore_cache is None:
        chroma_dir = get_chroma_dir()
        Path(chroma_dir).mkdir(parents=True, exist_ok=True)
        _vectorstore_cache = Chroma(
            collection_name=get_collection_name(),
            embedding_function=get_embeddings(),
            persist_directory=chroma_dir,
        )
    return _vectorstore_cache


# --- File Loading & Redaction ---
def _read_sections(file_path: Path) -> list[tuple[str, str]]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        sections: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append((f"page-{idx}", text))
        return sections

    raw_text = file_path.read_text(encoding="utf-8-sig")
    if suffix == ".json":
        parsed = json.loads(raw_text)
        return [("json-body", json.dumps(parsed, indent=2))]

    if suffix == ".md":
        return _merge_heading_only_sections(_split_markdown_sections(raw_text))

    return [("body", raw_text)]


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_heading = "overview"
    buffer: list[str] = []

    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            if buffer:
                content = "\n".join(buffer).strip()
                if content:
                    sections.append((current_heading, content))
                buffer = []
            current_heading = line.lstrip("#").strip() or current_heading
        buffer.append(line)

    if buffer:
        content = "\n".join(buffer).strip()
        if content:
            sections.append((current_heading, content))

    return sections or [("overview", text)]


def _is_heading_only(text: str) -> bool:
    return all(line.lstrip().startswith("#") for line in text.splitlines() if line.strip())


def _merge_heading_only_sections(sections: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: list[tuple[str, str]] = []
    pending: list[str] = []

    for name, content in sections:
        if _is_heading_only(content):
            pending.append(content)
            continue
        merged.append((name, "\n".join([*pending, content])))
        pending = []

    if pending:
        merged.append((sections[-1][0], "\n".join(pending)))

    return merged


def _document_title(sections: list[tuple[str, str]]) -> str:
    first_line = next(iter(sections[0][1].splitlines()), "") if sections else ""
    return redact_pii(first_line).text if first_line.startswith("# ") else ""


def load_and_redact_file(
    file_path: Path,
    doc_type: str = "sop",
    version: str = "1.0",
    source_name: str | None = None,
) -> tuple[list[Document], dict[str, int], str]:
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")

    display_source = source_name or file_path.name
    sections = _read_sections(file_path)
    title = _document_title(sections) if suffix == ".md" else ""
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)

    total_counts: dict[str, int] = {}
    redacted_snippets: list[str] = []
    documents: list[Document] = []
    chunk_idx = 0

    for section_name, section_text in sections:
        result = redact_pii(section_text)
        for key, value in result.counts.items():
            total_counts[key] = total_counts.get(key, 0) + value
        if result.text.strip():
            redacted_snippets.append(result.text.strip())

        section_label = redact_pii(section_name).text
        chunks = splitter.split_text(result.text)
        for chunk_text in chunks:
            if not chunk_text.strip():
                continue
            if title and title not in chunk_text.splitlines():
                chunk_text = f"{title}\n{chunk_text}"
            chunk_idx += 1
            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source": display_source,
                        "doc_type": doc_type,
                        "version": version,
                        "section": section_label,
                        "chunk_id": f"c{chunk_idx}",
                        "redacted_count": result.total_redactions,
                    },
                )
            )

    preview = "\n\n".join(redacted_snippets)[:600]
    return documents, total_counts, preview


# --- Ingestion Entrypoints ---
def _delete_existing_source(vectorstore: Chroma, source_name: str) -> None:
    try:
        existing = vectorstore.get(where={"source": source_name})
        ids = existing.get("ids") if isinstance(existing, dict) else None
        if ids:
            vectorstore.delete(ids=ids)
    except Exception:
        return


def ingest_file(
    file_path: Path,
    doc_type: str = "sop",
    version: str = "1.0",
    source_name: str | None = None,
) -> dict[str, Any]:
    documents, counts, preview = load_and_redact_file(
        file_path=file_path,
        doc_type=doc_type,
        version=version,
        source_name=source_name,
    )
    display_source = source_name or file_path.name
    vectorstore = get_vectorstore()
    _delete_existing_source(vectorstore, display_source)

    if documents:
        ids = [f"{display_source}::{doc.metadata['chunk_id']}" for doc in documents]
        vectorstore.add_documents(documents=documents, ids=ids)

    return {
        "source": display_source,
        "doc_type": doc_type,
        "version": version,
        "chunks_indexed": len(documents),
        "redactions": counts,
        "total_redactions": sum(counts.values()),
        "redacted_preview": preview,
    }


def ingest_directory(
    directory: Path,
    doc_type: str = "sop",
    version: str = "1.0",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            inferred_type = "api_spec" if "api" in path.stem.lower() else doc_type
            results.append(ingest_file(path, doc_type=inferred_type, version=version))
    return results


def delete_document(source: str) -> int:
    vectorstore = get_vectorstore()
    ids = vectorstore.get(where={"source": source}).get("ids") or []
    if ids:
        vectorstore.delete(ids=ids)
    return len(ids)


def list_documents() -> list[dict[str, Any]]:
    vectorstore = get_vectorstore()
    data = vectorstore.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    grouped: dict[str, dict[str, Any]] = {}
    section_redactions: dict[str, dict[str, int]] = {}

    for meta in metadatas:
        if not isinstance(meta, dict):
            continue
        source = str(meta.get("source", "unknown"))
        section = str(meta.get("section", "general"))
        entry = grouped.setdefault(
            source,
            {
                "source": source,
                "doc_type": str(meta.get("doc_type", "general")),
                "version": str(meta.get("version", "1.0")),
                "chunks": 0,
                "redacted_count": 0,
            },
        )
        entry["chunks"] += 1
        counts = section_redactions.setdefault(source, {})
        counts[section] = max(
            counts.get(section, 0),
            int(meta.get("redacted_count", 0) or 0),
        )

    for source, entry in grouped.items():
        entry["redacted_count"] = sum(section_redactions.get(source, {}).values())

    return sorted(grouped.values(), key=lambda item: item["source"])


# --- CLI Entrypoint ---
def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ingest docs into local ChromaDB.")
    parser.add_argument("--dir", type=Path, default=Path(os.getenv("SAMPLE_DOCS_DIR", "./sample_docs")))
    parser.add_argument("--doc-type", type=str, default="sop")
    parser.add_argument("--version", type=str, default="1.0")
    args = parser.parse_args()

    summaries = ingest_directory(args.dir, doc_type=args.doc_type, version=args.version)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
