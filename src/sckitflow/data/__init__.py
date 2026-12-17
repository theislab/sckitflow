from typing import Any

from sckitflow.data import _dims as dims
from sckitflow.data import _group_encoders as group_encoders
from sckitflow.data import _mixins as mixins
from sckitflow.data import _utils as utils
from sckitflow.data import conditions, containers, schemas
from sckitflow.data._datamodule import FlowDataModule
from sckitflow.data._dims import DataDimensions
from sckitflow.data._group_encoders import (
    AffineTransformerConfig,
    GroupEncoderConfig,
    IdentityTransformerConfig,
    LabelEncoderConfig,
    Log1pTransformerConfig,
    OneHotEncoderConfig,
)
from sckitflow.data._manager import DataManager, DataManagerConfig, LoaderKwargs
from sckitflow.data.conditions import GroupConditionConfig, SourceConditionConfig, TargetConditionConfig

__all__ = [
    "conditions",
    "GroupConditionConfig",
    "SourceConditionConfig",
    "TargetConditionConfig",
    "FlowDataModule",
    "DataDimensions",
    "containers",
    "dims",
    "group_encoders",
    "mixins",
    "utils",
    "schemas",
    "DataManager",
    "DataManagerConfig",
    "GroupEncoderConfig",
    "LabelEncoderConfig",
    "OneHotEncoderConfig",
    "IdentityTransformerConfig",
    "Log1pTransformerConfig",
    "AffineTransformerConfig",
    "Loader",
    "EvalLoader",
    "LoaderKwargs",
]

_LAZY = frozenset({"Loader", "EvalLoader"})


def __getattr__(name: str) -> Any:
    """The loaders take a while to import, so they are loaded on first access."""
    if name in _LAZY:
        from sckitflow.data import _loader

        return getattr(_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
