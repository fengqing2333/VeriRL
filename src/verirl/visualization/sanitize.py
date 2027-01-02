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
# Spaces and non-ASCII characters are valid in all three path families.  A
# path therefore continues to a line/field delimiter rather than the next
# whitespace.  This deliberately over-redacts prose after a path in free text:
# privacy is preferred to preserving an uncertain boundary.
_PATH_START = r"[^\s<>\"'`|]"
_PATH_REST = r"[^\n\r\t<>\"'`|]*"
_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]" + _PATH_START + _PATH_REST)
_UNC_PATH = re.compile(r"\\\\" + _PATH_START + _PATH_REST)
_POSIX_PATH = re.compile(r"(?<![<\w:/])/" + _PATH_START + _PATH_REST)
_HOME_PATH = re.compile(r"(?<![\w])~[\\/]" + _PATH_START + _PATH_REST)
_TEXT_SEGMENT_CHARS = r"[^\s<>\"'`|\\/]"
_TEXT_SEGMENT = _TEXT_SEGMENT_CHARS + "+"
_TEXT_DIR = rf"(?:{_TEXT_SEGMENT}(?:[ \t]+{_TEXT_SEGMENT})*[\\/])"
_TEXT_DOTTED_NAME = _TEXT_SEGMENT_CHARS + r"*\.[^\s<>\"'`|\\/]+"
# In free text, allow spaces in a final filename only when the final token has
# an extension.  Otherwise "path/name followed by prose" would be swallowed
# wholesale.  Whole-field identifiers use the wider patterns above.
_TEXT_FINAL = (
    rf"(?:{_TEXT_SEGMENT}(?:[ \t]+{_TEXT_SEGMENT})*[ \t]+{_TEXT_DOTTED_NAME}"
    rf"|{_TEXT_SEGMENT})"
)
_TEXT_PATH_BODY = rf"{_TEXT_DIR}*{_TEXT_FINAL}"
_TEXT_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]" + _TEXT_PATH_BODY)
_TEXT_UNC_PATH = re.compile(r"\\\\" + _TEXT_PATH_BODY)
_TEXT_POSIX_PATH = re.compile(r"(?<![<\w:/])/{1,2}" + _TEXT_PATH_BODY)
_TEXT_HOME_PATH = re.compile(r"(?<![\w])~[\\/]" + _TEXT_PATH_BODY)
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_LONG_HEX = re.compile(r"\b[A-Fa-f0-9]{40,}\b")
_CN_MOBILE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RUN_CHARS = re.compile(r"[\t\f\v]+")


def _redact(text: str, *, wide_paths: bool) -> str:
    common = (
        (_PRIVATE_KEY, "[REDACTED_PRIVATE_KEY]"),
        (_BEARER, "Bearer [REDACTED_TOKEN]"),
        (_SECRET, "[REDACTED_SECRET]"),
        (_URL, "[REDACTED_URL]"),
        (_EMAIL, "[REDACTED_EMAIL]"),
        (_LONG_HEX, "[REDACTED_LONG_HEX]"),
        (_CN_MOBILE, "[REDACTED_PHONE]"),
    )
    paths = (
        (
            (_UNC_PATH, "[REDACTED_PATH]"),
            (_WINDOWS_PATH, "[REDACTED_PATH]"),
            (_POSIX_PATH, "[REDACTED_PATH]"),
            (_HOME_PATH, "[REDACTED_PATH]"),
        )
        if wide_paths
        else (
            (_TEXT_UNC_PATH, "[REDACTED_PATH]"),
            (_TEXT_WINDOWS_PATH, "[REDACTED_PATH]"),
            (_TEXT_POSIX_PATH, "[REDACTED_PATH]"),
            (_TEXT_HOME_PATH, "[REDACTED_PATH]"),
        )
    )
    result = text
    for pattern, replacement in common:
        result = pattern.sub(replacement, result)
    for pattern, replacement in paths:
        result = pattern.sub(replacement, result)
    return result


def sanitize_label(value: object, *, max_chars: int = 100) -> str:
    """Render one untrusted single-line label without paths or secrets."""
    if not isinstance(value, str):
        value = str(value)
    collapsed = " ".join(_CONTROL.sub(" ", value).split())
    collapsed = _redact(collapsed, wide_paths=True)
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 3] + "..."
    return collapsed


def sanitize_identifier_map(values: object, *, max_chars: int = 100) -> dict[str, str]:
    """Map each raw identifier to a unique, deterministic display identifier.

    A single identifier keeps its ordinary redacted label.  Only when two or
    more distinct raw values collapse to the same display label are sorted,
    stable per-value suffixes added.  The caller keeps raw values for matching
    and statistics; the exported report never needs to include them.  This is
    intentionally independent of input row order and does not hash secrets.
    """
    if isinstance(values, (str, bytes)):
        raise TypeError("values must be an iterable of identifiers, not one string")
    raw_values = sorted({str(value) for value in values})  # type: ignore[union-attr]
    grouped: dict[str, list[str]] = {}
    for raw in raw_values:
        base = sanitize_label(raw, max_chars=max_chars)
        grouped.setdefault(base, []).append(raw)
    result: dict[str, str] = {}
    used = {base for base, raws in grouped.items() if len(raws) == 1}
    for base in sorted(grouped):
        raws = grouped[base]
        if len(raws) == 1:
            result[raws[0]] = base
            continue
        for index, raw in enumerate(raws, start=1):
            suffix = f" [id {index}]"
            prefix_length = max(1, max_chars - len(suffix))
            candidate = sanitize_label(raw, max_chars=prefix_length).rstrip() + suffix
            bump = index
            while candidate in used:
                bump += 1
                suffix = f" [id {bump}]"
                prefix_length = max(1, max_chars - len(suffix))
                candidate = sanitize_label(raw, max_chars=prefix_length).rstrip() + suffix
            used.add(candidate)
            result[raw] = candidate
    return result


def sanitize_text(value: object, *, max_chars: int = 800) -> str:
    """Bound and lightly redact untrusted prompt/completion display text."""
    if not isinstance(value, str):
        value = str(value)
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _WHITESPACE_RUN_CHARS.sub(" ", text)
    text = _redact(text, wide_paths=False).strip()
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
