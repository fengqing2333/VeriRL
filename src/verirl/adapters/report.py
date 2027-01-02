"""Structured conversion reports shared by external-log adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from verirl.schema import RolloutRecord


@dataclass(frozen=True, slots=True)
class AdapterWarning:
    """A non-fatal, source-addressable limitation discovered during conversion."""

    code: str
    message: str
    line_number: int | None = None
    field_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConversionReport:
    """Auditable summary of field mapping, grouping, warnings, and skipped rows."""

    adapter: str
    source_records: int = 0
    converted_records: int = 0
    skipped_records: int = 0
    task_reward_key: str | None = None
    task_reward_key_source: str = "none"
    field_paths: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] | None = None
    warnings: list[AdapterWarning] = field(default_factory=list)

    def warn(
        self,
        code: str,
        message: str,
        *,
        line_number: int | None = None,
        field_path: str | None = None,
    ) -> None:
        self.warnings.append(
            AdapterWarning(
                code=code,
                message=message,
                line_number=line_number,
                field_path=field_path,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "source_records": self.source_records,
            "converted_records": self.converted_records,
            "skipped_records": self.skipped_records,
            "task_reward_key": self.task_reward_key,
            "task_reward_key_source": self.task_reward_key_source,
            "field_paths": dict(self.field_paths),
            "provenance": self.provenance,
            "warnings": [warning.to_dict() for warning in self.warnings],
        }


@dataclass(slots=True)
class ConversionResult:
    """Converted records paired with their conversion report."""

    records: list[RolloutRecord]
    report: ConversionReport
