"""Adapters to import rollout logs from external RL frameworks (e.g., TRL, custom scripts)."""

from verirl.adapters.generic import (
    GenericAdapterConfig,
    convert_generic_jsonl,
    convert_generic_jsonl_with_report,
    convert_generic_records,
    convert_generic_records_with_report,
    load_mapping,
)
from verirl.adapters.report import AdapterWarning, ConversionReport, ConversionResult
from verirl.adapters.trl import (
    VeriRLTRLCallback,
    convert_trl_jsonl,
    convert_trl_jsonl_with_report,
    convert_trl_record,
    convert_trl_records,
    convert_trl_records_with_report,
)
from verirl.adapters.trl_native import convert_trl_native_with_report

__all__ = [
    "AdapterWarning",
    "ConversionReport",
    "ConversionResult",
    "GenericAdapterConfig",
    "VeriRLTRLCallback",
    "convert_generic_jsonl",
    "convert_generic_jsonl_with_report",
    "convert_generic_records",
    "convert_generic_records_with_report",
    "convert_trl_jsonl",
    "convert_trl_jsonl_with_report",
    "convert_trl_native_with_report",
    "convert_trl_record",
    "convert_trl_records",
    "convert_trl_records_with_report",
    "load_mapping",
]
