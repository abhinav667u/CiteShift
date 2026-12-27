# --- Imports ---
import json
import os
import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.ingest import get_vectorstore
from app.pii_guard import redact_pii


# --- Prompts ---
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are MigraGuard, a strict enterprise migration assistant. "
            "Answer ONLY using the provided context. Cite every factual claim inline "
            "using the exact bracketed citation id shown in each block, e.g. [file.md#c1]. "
            "If the context does not contain the answer, state that clearly.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}",
        ),
    ]
)

TEST_CASE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a QA engineer generating migration verification test cases. "
            "Based strictly on the retrieved context and question, output ONLY a valid "
            "JSON array of 3 to 5 objects with keys: test_id, scenario, expected_result, risk_level. "
            "Allowed risk_level values are Low, Medium, High. Do not include commentary.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n{answer}",
        ),
    ]
)


# --- LLM Provider Factory ---
def get_llm() -> Any:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.1,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0.1,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


# --- Retrieval & Formatting ---
def retrieve_chunks(
    query: str,
    top_k: int = 3,
    doc_type: str | None = None,
) -> list[Document]:
    vectorstore = get_vectorstore()
    search_kwargs: dict[str, Any] = {"k": top_k}
    if doc_type:
        search_kwargs["filter"] = {"doc_type": doc_type}
    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    return retriever.invoke(query)


def _format_context(docs: list[Document]) -> tuple[str, list[dict[str, str]]]:
    blocks: list[str] = []
    citations: list[dict[str, str]] = []

    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        chunk_id = str(doc.metadata.get("chunk_id", "c0"))
        section = str(doc.metadata.get("section", "general"))
        doc_type = str(doc.metadata.get("doc_type", "general"))
        citation_id = f"{source}#{chunk_id}"
        blocks.append(f"[{citation_id}] (section: {section})\n{doc.page_content}")
        citations.append(
            {
                "id": citation_id,
                "source": source,
                "section": section,
                "doc_type": doc_type,
                "snippet": doc.page_content[:280],
            }
        )

    return "\n\n".join(blocks), citations


def _parse_test_cases(raw_output: str) -> list[dict[str, str]]:
    cleaned = raw_output.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        array_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if not array_match:
            return []
        try:
            parsed = json.loads(array_match.group(0))
        except json.JSONDecodeError:
            return []

    if not isinstance(parsed, list):
        return []

    normalized: list[dict[str, str]] = []
    for idx, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            continue
        risk = str(item.get("risk_level", "Medium")).capitalize()
        if risk not in {"Low", "Medium", "High"}:
            risk = "Medium"
        normalized.append(
            {
                "test_id": str(item.get("test_id") or f"TC-{idx:03d}"),
                "scenario": str(item.get("scenario", "")),
                "expected_result": str(item.get("expected_result", "")),
                "risk_level": risk,
            }
        )
    return normalized


# --- Citation Guardrail ---
CITATION_TAG_RE = re.compile(r"\[([^\[\]]+#c\d+)\]")


def verify_citations(
    answer: str,
    citations: list[dict[str, str]],
) -> dict[str, Any]:
    valid_ids = {item["id"] for item in citations}
    cited_ids = list(dict.fromkeys(CITATION_TAG_RE.findall(answer)))
    verified = [cid for cid in cited_ids if cid in valid_ids]
    unverified = [cid for cid in cited_ids if cid not in valid_ids]
    return {
        "verified_citations": verified,
        "unverified_citations": unverified,
        "citation_guardrail_passed": bool(verified) and not unverified,
    }


# --- Pipeline Execution ---
def run_rag_pipeline(
    question: str,
    top_k: int = 3,
    doc_type: str | None = None,
) -> dict[str, Any]:
    safe_query = redact_pii(question)
    docs = retrieve_chunks(safe_query.text, top_k=top_k, doc_type=doc_type)

    if not docs:
        return {
            "answer": "No matching documents found in the index. Ingest docs first.",
            "citations": [],
            "test_cases": [],
            "query_redactions": safe_query.total_redactions,
            "verified_citations": [],
            "unverified_citations": [],
            "citation_guardrail_passed": False,
        }

    context_text, citations = _format_context(docs)
    llm = get_llm()
    parser = StrOutputParser()

    answer_chain = ANSWER_PROMPT | llm | parser
    answer = answer_chain.invoke({"context": context_text, "question": safe_query.text}).strip()
    guardrail = verify_citations(answer, citations)

    testcase_chain = TEST_CASE_PROMPT | llm | parser
    raw_test_cases = testcase_chain.invoke(
        {"context": context_text, "question": safe_query.text, "answer": answer}
    )
    test_cases = _parse_test_cases(raw_test_cases)

    return {
        "answer": answer,
        "citations": citations,
        "test_cases": test_cases,
        "query_redactions": safe_query.total_redactions,
        **guardrail,
    }
