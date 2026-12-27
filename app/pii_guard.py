# --- Imports ---
from dataclasses import dataclass, field
import re


# --- Patterns ---
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
INTL_PHONE_RE = re.compile(
    r"(?<!\w)\+\d{1,3}[\s.\-]?(?:\d{5}[\s.\-]?\d{5}|\(?\d{2,4}\)?[\s.\-]?\d{3,4}[\s.\-]?\d{3,4})(?!\w)"
)
LOCAL_PHONE_RE = re.compile(
    r"(?<!\w)(?:\(\d{3}\)\s*|\d{3}[\s.\-])\d{3}[\s.\-]\d{4}(?!\w)"
)
BEARER_TOKEN_RE = re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9._\-]{12,})")
GOOGLE_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")
PREFIXED_KEY_RE = re.compile(
    r"\b(?:sk|pk|ak|ghp|xox[baprs]|mg_demo|tok_demo)[-_][A-Za-z0-9_\-]{10,}\b"
)
KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|x-api-key|client[_-]?secret|secret[_-]?key|webhook[_-]?secret|access[_-]?token|auth[_-]?token|password)\b(\s*[:=]\s*[\"']?)(?!\[REDACTED_)(?=[A-Za-z0-9._\-]*[\d_\-])([A-Za-z0-9._\-]{8,})([\"']?)"
)


# --- Models ---
@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total_redactions(self) -> int:
        return sum(self.counts.values())


# --- Redaction Functions ---
def redact_pii(text: str) -> RedactionResult:
    if not text:
        return RedactionResult(text="", counts={})

    counts: dict[str, int] = {}
    redacted = text

    redacted, n = BEARER_TOKEN_RE.subn(r"\1 [REDACTED_TOKEN]", redacted)
    if n:
        counts["bearer_token"] = counts.get("bearer_token", 0) + n

    redacted, n = GOOGLE_KEY_RE.subn("[REDACTED_API_KEY]", redacted)
    if n:
        counts["api_key"] = counts.get("api_key", 0) + n

    redacted, n = PREFIXED_KEY_RE.subn("[REDACTED_API_KEY]", redacted)
    if n:
        counts["api_key"] = counts.get("api_key", 0) + n

    redacted, n = KV_SECRET_RE.subn(r"\1\2[REDACTED_API_KEY]\4", redacted)
    if n:
        counts["api_key"] = counts.get("api_key", 0) + n

    redacted, n = EMAIL_RE.subn("[REDACTED_EMAIL]", redacted)
    if n:
        counts["email"] = counts.get("email", 0) + n

    redacted, n = INTL_PHONE_RE.subn("[REDACTED_PHONE]", redacted)
    if n:
        counts["phone"] = counts.get("phone", 0) + n

    redacted, n = LOCAL_PHONE_RE.subn("[REDACTED_PHONE]", redacted)
    if n:
        counts["phone"] = counts.get("phone", 0) + n

    return RedactionResult(text=redacted, counts=counts)


def redact_text(text: str) -> str:
    return redact_pii(text).text
