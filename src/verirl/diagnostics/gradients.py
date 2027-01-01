"""Optional, torch-free diagnostics for explicit gradient components.

The caller supplies already-extracted gradient vectors (for example flattened numpy arrays).
This module computes L2 norms and pairwise cosine similarities without importing torch or
requiring a model, GPU, network, or training framework. Missing gradients stay unavailable.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class CosineResult:
    """Pairwise cosine similarity; ``cosine`` is null when mathematically undefined."""

    left: str
    right: str
    cosine: float | None
    defined: bool
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GradientDiagnostics:
    """Norm, zero-boundary, and cosine summary for explicit gradient components."""

    status: str
    available: bool
    reason: str | None
    norms: dict[str, float | None]
    zero_norm_components: list[str]
    unavailable_components: list[str]
    cosine_pairs: list[CosineResult]
    zero_tolerance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "available": self.available,
            "reason": self.reason,
            "norms": dict(self.norms),
            "zero_norm_components": list(self.zero_norm_components),
            "unavailable_components": list(self.unavailable_components),
            "cosine_pairs": [row.to_dict() for row in self.cosine_pairs],
            "zero_tolerance": self.zero_tolerance,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def diagnose_gradients(
    gradients: Mapping[str, Sequence[float] | np.ndarray | None],
    *,
    zero_tolerance: float = 0.0,
) -> GradientDiagnostics:
    """Compute L2 norms and pairwise cosines from explicit flat gradient components.

    ``None`` means the gradient was not supplied (unavailable); a supplied zero vector has
    a real norm of 0 and is listed under ``zero_norm_components``. Cosine for a zero-norm
    vector is explicitly undefined (null), never fabricated as 0 or 1.
    """
    if not isinstance(gradients, Mapping) or not gradients:
        raise ValueError("gradients must be a non-empty mapping of component name to vector.")
    if (
        isinstance(zero_tolerance, bool)
        or not isinstance(zero_tolerance, (int, float))
        or not math.isfinite(float(zero_tolerance))
        or float(zero_tolerance) < 0.0
    ):
        raise ValueError("zero_tolerance must be a finite number >= 0.")
    tolerance = float(zero_tolerance)

    arrays: dict[str, np.ndarray | None] = {}
    norms: dict[str, float | None] = {}
    zero_components: list[str] = []
    unavailable: list[str] = []
    for raw_name, value in gradients.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Gradient component names must be non-empty strings.")
        if value is None:
            arrays[raw_name] = None
            norms[raw_name] = None
            unavailable.append(raw_name)
            continue
        array = np.asarray(value, dtype=np.float64)
        if array.ndim != 1 or array.size == 0:
            raise ValueError(
                f"Gradient component '{raw_name}' must be a non-empty 1-D vector, "
                f"got shape {array.shape}."
            )
        if not bool(np.all(np.isfinite(array))):
            raise ValueError(f"Gradient component '{raw_name}' contains NaN or Inf.")
        norm = math.sqrt(float(np.dot(array, array)))
        arrays[raw_name] = array
        norms[raw_name] = float(norm)
        if norm <= tolerance:
            zero_components.append(raw_name)

    names = list(gradients)
    cosine_pairs: list[CosineResult] = []
    for left_idx, left in enumerate(names):
        for right in names[left_idx + 1 :]:
            left_vec = arrays[left]
            right_vec = arrays[right]
            if left_vec is None or right_vec is None:
                continue
            if left_vec.size != right_vec.size:
                raise ValueError(
                    f"Gradient components '{left}' and '{right}' have different lengths "
                    f"({left_vec.size} vs {right_vec.size}); cosine is undefined."
                )
            left_norm = norms[left]
            right_norm = norms[right]
            if left_norm is None or right_norm is None:
                continue
            if left_norm <= tolerance or right_norm <= tolerance:
                reason = "zero_norm_vector"
                if left_norm <= tolerance and right_norm > tolerance:
                    reason = f"left component '{left}' has zero norm"
                elif right_norm <= tolerance and left_norm > tolerance:
                    reason = f"right component '{right}' has zero norm"
                cosine_pairs.append(
                    CosineResult(
                        left=left,
                        right=right,
                        cosine=None,
                        defined=False,
                        reason=reason,
                    )
                )
                continue
            raw_cosine = float(np.dot(left_vec, right_vec) / (left_norm * right_norm))
            cosine = max(-1.0, min(1.0, raw_cosine))
            cosine_pairs.append(
                CosineResult(
                    left=left,
                    right=right,
                    cosine=float(cosine),
                    defined=True,
                    reason=None,
                )
            )

    if not unavailable:
        status = "available"
        available = True
        reason = None
    elif len(unavailable) == len(names):
        status = "unavailable"
        available = False
        reason = "No gradient components were supplied; norms and cosines are unavailable."
    else:
        status = "partial"
        available = False
        reason = (
            "Some gradient components were not supplied; pair cosines involving them are "
            "unavailable."
        )
    return GradientDiagnostics(
        status=status,
        available=available,
        reason=reason,
        norms=norms,
        zero_norm_components=zero_components,
        unavailable_components=unavailable,
        cosine_pairs=cosine_pairs,
        zero_tolerance=tolerance,
    )
