# --- Imports ---
from itertools import dropwhile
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
            "Put exactly one citation id inside each pair of brackets; to cite several blocks, "
            "write them side by side, e.g. [file.md#c1][file.md#c2]. "
            "If the context does not contain the answer, state that clearly.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}\n\n"
            "Answer using only the context. End every sentence with the bracketed citation id "
            "of the block it came from, copied exactly from that block's first line. "
            "A sentence without a citation id is not allowed.",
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
            "Each object must test a different behaviour. "
            "Allowed risk_level values are Low, Medium, High. Do not include commentary.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n{answer}",
        ),
    ]
)


# --- Test Case Schema ---
JSON_START_RE = re.compile(r"[\[{]")
CASE_KEY_ALIASES = {
    "test_id": ("testid", "id", "testcaseid"),
    "scenario": ("scenario", "testscenario", "description", "testcase", "title"),
    "expected_result": (
        "expectedresult",
        "expectedresults",
        "expected",
        "expectedoutcome",
        "expectedoutput",
        "expectedbehavior",
        "expectedbehaviour",
    ),
    "risk_level": ("risklevel", "risk", "priority", "severity"),
}


# --- LLM Provider Factory ---
def get_llm() -> Any:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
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


def _snippet(text: str) -> str:
    body = dropwhile(lambda line: not line.strip() or line.lstrip().startswith("#"), text.splitlines())
    return ("\n".join(body).strip() or text)[:280]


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
                "snippet": _snippet(doc.page_content),
            }
        )

    return "\n\n".join(blocks), citations


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(filter(None, map(_as_text, value)))
    if isinstance(value, dict):
        return "; ".join(f"{key}: {_as_text(item)}" for key, item in value.items())
    return str(value).strip()


def _normalize_case(item: dict[str, Any]) -> dict[str, str] | None:
    values = {re.sub(r"[^a-z]", "", str(key).lower()): _as_text(value) for key, value in item.items()}
    case = {
        field: next((values[alias] for alias in aliases if values.get(alias)), "")
        for field, aliases in CASE_KEY_ALIASES.items()
    }
    if not case["scenario"] or not case["expected_result"]:
        return None
    risk = case["risk_level"].capitalize()
    case["risk_level"] = risk if risk in {"Low", "Medium", "High"} else "Medium"
    return case


def _find_cases(value: Any) -> list[dict[str, str]]:
    if isinstance(value, dict):
        case = _normalize_case(value)
        if case:
            return [case]
        value = list(value.values())
    if isinstance(value, list):
        return [case for item in value for case in _find_cases(item)]
    return []


def _parse_test_cases(raw_output: str) -> list[dict[str, str]]:
    decoder = json.JSONDecoder()
    cases: list[dict[str, str]] = []
    position = 0

    while match := JSON_START_RE.search(raw_output, position):
        try:
            value, position = decoder.raw_decode(raw_output, match.start())
        except json.JSONDecodeError:
            position = match.start() + 1
            continue
        cases.extend(_find_cases(value))

    unique = list({(case["scenario"], case["expected_result"]): case for case in cases}.values())
    used_ids = {case["test_id"] for case in unique if case["test_id"]}
    next_idx = 1
    for case in unique:
        if not case["test_id"]:
            while f"TC-{next_idx:03d}" in used_ids:
                next_idx += 1
            case["test_id"] = f"TC-{next_idx:03d}"
            used_ids.add(case["test_id"])
            next_idx += 1
    return unique


# --- Citation Guardrail ---
BRACKET_PATTERN = r"\[[^\[\]]*\]"
CHUNK_MARK_RE = re.compile(r"#\s*c\s*(\d+)\b", re.IGNORECASE)
SEPARATOR_RE = re.compile(r"^(?:[\s,;&]|and(?=\s))+", re.IGNORECASE)
FILE_NAME_RE = re.compile(r"\.(?:md|txt|json|pdf)\b", re.IGNORECASE)


def _parse_citation_tag(group: str, valid_ids: set[str]) -> list[str]:
    if group in valid_ids:
        return [group]
    text = group.replace("`", "").replace("*", "").strip()
    marks = list(CHUNK_MARK_RE.finditer(text))
    if not marks:
        return [text] if FILE_NAME_RE.search(text) else []

    ids: list[str] = []
    source = ""
    end = 0
    for mark in marks:
        prefix = text[end : mark.start()]
        if end:
            prefix = SEPARATOR_RE.sub("", prefix)
        source = prefix.strip() or source
        ids.append(f"{source}#c{mark.group(1)}")
        end = mark.end()
    if re.search(r"\w", SEPARATOR_RE.sub("", text[end:])):
        ids.append(text)
    return ids


def _extract_citation_ids(answer: str, valid_ids: set[str]) -> list[str]:
    literal = [re.escape(f"[{cid}]") for cid in sorted(valid_ids, key=len, reverse=True)]
    tag_re = re.compile("|".join([*literal, BRACKET_PATTERN]))

    cited: list[str] = []
    for match in tag_re.finditer(answer):
        cited.extend(_parse_citation_tag(match.group(0)[1:-1], valid_ids))

    remainder = tag_re.sub(" ", answer)
    for mark in CHUNK_MARK_RE.finditer(remainder):
        words = remainder[max(0, mark.start() - 80) : mark.start()].split()
        source = words[-1].lstrip("([{<`*\u3010") if words else ""
        cited.append(f"{source}#c{mark.group(1)}")

    return list(dict.fromkeys(cited))


def verify_citations(
    answer: str,
    citations: list[dict[str, str]],
) -> dict[str, Any]:
    valid_ids = {item["id"] for item in citations}
    cited_ids = _extract_citation_ids(answer, valid_ids)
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
