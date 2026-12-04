"""Deprecated alias of :mod:`sckitflow.training`."""

import warnings

from sckitflow.training import TrainingPlan

__all__ = ["TrainingPlan"]

warnings.warn(
    "`sckitflow.trainer` is renamed to `sckitflow.training`; import from there instead.",
    FutureWarning,
    stacklevel=2,
)
