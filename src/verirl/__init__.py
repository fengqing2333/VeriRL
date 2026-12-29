"""VeriRL: Framework-agnostic RLVR diagnostics and transparent single-GPU post-training."""

from verirl.schema import RolloutRecord, RolloutValidationError, dump_rollouts, load_rollouts

__all__ = [
    "__version__",
    "RolloutRecord",
    "RolloutValidationError",
    "dump_rollouts",
    "load_rollouts",
]
__version__ = "0.2.0"
