"""Adapters to import rollout logs from external RL frameworks (e.g., TRL, custom scripts)."""

from verirl.adapters.generic import (
    GenericAdapterConfig,
    convert_generic_jsonl,
    convert_generic_records,
    load_mapping,
)
from verirl.adapters.trl import (
    VeriRLTRLCallback,
    convert_trl_jsonl,
    convert_trl_record,
    convert_trl_records,
)

__all__ = [
    "GenericAdapterConfig",
    "VeriRLTRLCallback",
    "convert_generic_jsonl",
    "convert_generic_records",
    "convert_trl_jsonl",
    "convert_trl_record",
    "convert_trl_records",
    "load_mapping",
]
