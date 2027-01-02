"""Finite numeric validation, stable group statistics, and strict JSON output.

The diagnostic paths must never turn invalid numeric input into a passing
verdict.  These helpers centralize those boundaries so Python API calls and
CLI calls apply the same rules.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def require_real(value: Any, name: str) -> float:
    """Return a finite float, rejecting booleans, strings, NaN, and infinities."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def require_positive_finite(value: Any, name: str) -> float:
    """Return a finite strictly positive float."""
    result = require_real(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0, got {result}.")
    return result


def require_nonnegative_finite(value: Any, name: str) -> float:
    """Return a finite non-negative float."""
    result = require_real(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be >= 0, got {result}.")
    return result


def require_integer(value: Any, name: str, *, minimum: int | None = None) -> int:
    """Return a real int (not bool or float), optionally enforcing a minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def require_ddof(value: Any, name: str = "std_ddof") -> int:
    """Accept only integer 0 or 1; booleans and floats are not valid corrections."""
    result = require_integer(value, name)
    if result not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1, got {result}.")
    return result


def finite_fsum(values: Sequence[float], name: str) -> float:
    """Sum finite values with overflow reported as a controlled ValueError."""
    try:
        result = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"Numeric overflow while computing {name}.") from exc
    if not math.isfinite(result):
        raise ValueError(f"Numeric overflow while computing {name}.")
    return result


def stable_mean_std(
    values: Sequence[float],
    *,
    ddof: int = 0,
    name: str = "rewards",
) -> tuple[float, float]:
    """Compute mean and standard deviation without avoidable intermediate overflow.

    The mean divides each value before summation.  The variance is evaluated in
    units of the maximum absolute centered deviation and scaled back afterwards.
    A genuinely unrepresentable standard deviation or mean raises ValueError.
    """
    correction = require_ddof(ddof, "ddof")
    if not values:
        raise ValueError(f"Cannot compute group statistics for empty {name}.")
    if correction == 1 and len(values) < 2:
        raise ValueError(f"Sample standard deviation (ddof=1) requires at least two {name}.")
    numeric = [require_real(value, name) for value in values]
    count = len(numeric)
    mean = finite_fsum([value / count for value in numeric], f"the mean of {name}")
    centered = [value - mean for value in numeric]
    if not all(math.isfinite(value) for value in centered):
        raise ValueError(f"Numeric overflow while centering {name}.")
    scale = max(abs(value) for value in centered)
    if scale == 0.0:
        return mean, 0.0
    scaled_squares = [(value / scale) ** 2 for value in centered]
    scaled_variance = finite_fsum(scaled_squares, f"the variance of {name}") / (
        count - correction
    )
    std = scale * math.sqrt(scaled_variance)
    if not math.isfinite(std):
        raise ValueError(f"Numeric overflow while computing the standard deviation of {name}.")
    return mean, std


def stable_mean(values: Sequence[float], *, name: str = "values") -> float:
    """Return a finite mean using scaled summation."""
    if not values:
        raise ValueError(f"Cannot compute the mean of empty {name}.")
    numeric = [require_real(value, name) for value in values]
    return finite_fsum([value / len(numeric) for value in numeric], f"the mean of {name}")


def group_statistics(
    rewards: Sequence[float],
    *,
    eps: float,
    ddof: int = 0,
    name: str = "rewards",
) -> tuple[float, float, list[float]]:
    """Return mean, standard deviation, and GRPO advantages for one group."""
    denominator_eps = require_positive_finite(eps, "eps")
    mean, std = stable_mean_std(rewards, ddof=ddof, name=name)
    advantages: list[float] = []
    for value in rewards:
        deviation = require_real(value, name) - mean
        denominator = std + denominator_eps
        if not math.isfinite(deviation) or not math.isfinite(denominator):
            raise ValueError(f"Numeric overflow while computing advantages for {name}.")
        advantage = deviation / denominator
        if not math.isfinite(advantage):
            raise ValueError(f"Numeric overflow while computing advantages for {name}.")
        advantages.append(float(advantage))
    return mean, std, advantages


def strict_json_loads(text: str) -> Any:
    """Decode JSON while rejecting non-standard NaN/Infinity constants."""

    def reject_constant(token: str) -> None:
        raise ValueError(f"non-standard JSON constant {token!r} is not allowed")

    return json.loads(text, parse_constant=reject_constant)


def strict_json_dumps(payload: Any, *, context: str, indent: int | None = 2) -> str:
    """Serialize only standards-compliant JSON; refuse NaN/Infinity and bad objects."""
    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=indent,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Refusing to serialize {context} as standards-compliant JSON: {exc}"
        ) from exc


def validate_finite_tree(payload: Any, *, context: str) -> None:
    """Check a JSON-like tree before rendering reports to text."""
    if isinstance(payload, float):
        if not math.isfinite(payload):
            raise ValueError(f"Refusing to report non-finite value in {context}: {payload!r}")
    elif isinstance(payload, Mapping):
        for key, value in payload.items():
            validate_finite_tree(value, context=f"{context}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            validate_finite_tree(value, context=f"{context}[{index}]")


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write UTF-8 text via a same-directory temporary file and atomic replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(text)
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
