"""Privacy-safe text normalization for the offline visualization export.

Log text is untrusted data.  This module only prepares bounded display text;
the HTML renderer must still serialize it as JSON and use textContent or SVG
text nodes, never HTML interpolation.
"""

from __future__ import annotations

import re
from pathlib import Path

_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_SECRET = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}"
    r")"
)
_URL = re.compile(r"(?i)\b(?:https?|ftp|file)://[^\s<>'\"]+")
_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\[^\s<>'\"]+")
_UNC_PATH = re.compile(r"\\\\[^\s<>'\"]+")
_POSIX_PATH = re.compile(
    r"(?<![\w:])/(?:home|Users|root|tmp|var|etc|opt|mnt|workspace|data|srv)/"
    r"[^\s<>'\"]+"
)
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_LONG_HEX = re.compile(r"\b[A-Fa-f0-9]{40,}\b")
_CN_MOBILE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RUN_CHARS = re.compile(r"[\t\f\v]+")


def _redact(text: str) -> str:
    replacements = (
        (_PRIVATE_KEY, "[REDACTED_PRIVATE_KEY]"),
        (_BEARER, "Bearer [REDACTED_TOKEN]"),
        (_SECRET, "[REDACTED_SECRET]"),
        (_URL, "[REDACTED_URL]"),
        (_UNC_PATH, "[REDACTED_PATH]"),
        (_WINDOWS_PATH, "[REDACTED_PATH]"),
        (_POSIX_PATH, "[REDACTED_PATH]"),
        (_EMAIL, "[REDACTED_EMAIL]"),
        (_LONG_HEX, "[REDACTED_LONG_HEX]"),
        (_CN_MOBILE, "[REDACTED_PHONE]"),
    )
    result = text
    for pattern, replacement in replacements:
        result = pattern.sub(replacement, result)
    return result


def sanitize_label(value: object, *, max_chars: int = 100) -> str:
    """Render one untrusted single-line label without paths or secrets."""
    if not isinstance(value, str):
        value = str(value)
    collapsed = " ".join(_CONTROL.sub(" ", value).split())
    collapsed = _redact(collapsed)
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 3] + "..."
    return collapsed


def sanitize_text(value: object, *, max_chars: int = 800) -> str:
    """Bound and lightly redact untrusted prompt/completion display text."""
    if not isinstance(value, str):
        value = str(value)
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _WHITESPACE_RUN_CHARS.sub(" ", text)
    text = _redact(text).strip()
    if len(text) > max_chars:
        return text[: max_chars - 18].rstrip() + "\n...[truncated]"
    return text


def display_source_name(value: str | Path | None, *, fallback: str) -> str:
    """Return a basename-only source label, never an absolute path."""
    if value is None:
        return fallback
    try:
        name = Path(str(value)).name
    except (OSError, ValueError):
        name = fallback
    return sanitize_label(name or fallback)
