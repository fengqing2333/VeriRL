"""Fail-closed path identity checks shared by every report-writing command.

The tool may replace a requested pre-existing *output*, but it must never
replace any input.  Existing paths are compared by file identity (including
hard links); not-yet-existing paths are compared by their resolved parent and
case-normalized name.  Ambiguous links and unsafe destination types are
rejected before the caller creates a directory or writes any bytes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

PathLike: TypeAlias = str | os.PathLike[str]
PathEntry: TypeAlias = tuple[str, PathLike]
PathEntries: TypeAlias = Mapping[str, PathLike | None] | Sequence[PathEntry]


def _entries(value: PathEntries | None, *, outputs: bool) -> list[PathEntry]:
    result: list[PathEntry] = []
    if value is None:
        return result
    iterator = value.items() if isinstance(value, Mapping) else value
    for raw_label, raw_path in iterator:
        label = str(raw_label)
        if raw_path is None:
            if outputs:
                continue
            raise ValueError(f"{label}: a protected input path cannot be null.")
        if not isinstance(raw_path, (str, os.PathLike)):
            raise ValueError(f"{label}: expected a filesystem path.")
        text = os.fspath(raw_path)
        if not isinstance(text, str):
            raise ValueError(f"{label}: path must be text, not bytes.")
        if not text or "\x00" in text:
            raise ValueError(f"{label}: empty or NUL-containing paths are unsafe.")
        result.append((label, text))
    return result


def _identity(path: str, *, output: bool) -> tuple[str, bool, os.stat_result | None]:
    candidate = Path(path)
    try:
        exists = candidate.exists()
        lexists = os.path.lexists(candidate)
        if output and lexists and candidate.is_symlink():
            raise ValueError(
                f"output {path!r} is a symbolic link; refusing to replace a link target ambiguously"
            )
        if output and exists and candidate.is_dir():
            raise ValueError(f"output {path!r} is a directory, not a file")
        if output and lexists and not exists:
            raise ValueError(f"output {path!r} is a dangling or unreadable link")
        resolved = str(candidate.resolve(strict=False))
        normalized = os.path.normcase(os.path.normpath(resolved))
        stat = candidate.stat() if exists else None
    except ValueError:
        raise
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot safely resolve path {path!r}: {exc}") from exc
    if not normalized:
        raise ValueError(f"cannot determine an absolute identity for path {path!r}")
    return normalized, exists, stat


def _same_file(left: os.stat_result | None, right: os.stat_result | None) -> bool:
    return bool(
        left is not None
        and right is not None
        and left.st_ino
        and right.st_ino
        and left.st_dev == right.st_dev
        and left.st_ino == right.st_ino
    )


def ensure_safe_output_paths(
    inputs: PathEntries | None = None,
    outputs: PathEntries | None = None,
) -> None:
    """Reject input/output or output/output aliases before any write.

    All supplied input paths are protected, including rollouts, reports,
    provenance manifests, policy reports and read-side mappings.  Existing
    output files may be replaced only when distinct from every input and every
    other output.  Nothing is created or modified by this function.
    """

    input_rows = _entries(inputs, outputs=False)
    output_rows = _entries(outputs, outputs=True)
    if not output_rows:
        return
    input_ids = [(label, raw, *_identity(raw, output=False)) for label, raw in input_rows]
    output_ids = [(label, raw, *_identity(raw, output=True)) for label, raw in output_rows]

    for out_label, out_raw, out_norm, out_exists, out_stat in output_ids:
        for in_label, in_raw, in_norm, in_exists, in_stat in input_ids:
            if out_norm == in_norm or (out_exists and in_exists and _same_file(out_stat, in_stat)):
                raise ValueError(
                    f"unsafe output path: {out_label} ({out_raw!r}) conflicts with "
                    f"protected input {in_label} ({in_raw!r}); no files were written."
                )

    for index, (left_label, left_raw, left_norm, left_exists, left_stat) in enumerate(output_ids):
        for right_label, right_raw, right_norm, right_exists, right_stat in output_ids[index + 1 :]:
            if left_norm == right_norm or (
                left_exists and right_exists and _same_file(left_stat, right_stat)
            ):
                raise ValueError(
                    f"unsafe output paths: {left_label} ({left_raw!r}) and "
                    f"{right_label} ({right_raw!r}) refer to the same destination; "
                    "no files were written."
                )
