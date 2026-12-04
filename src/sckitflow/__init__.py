from importlib.metadata import version

from sckitflow import core, data, dataset, training
from sckitflow._logging import get_logger  # not public API; kept importable for existing scripts
from sckitflow._model import Model, ModelConfig
from sckitflow._predict import predict_adata
from sckitflow.core import methods, probability_paths, surrogate

__version__ = version("sckitflow")

__all__ = [
    "predict_adata",
    "Model",
    "ModelConfig",
    "__version__",
    "core",
    "data",
    "dataset",
    "training",
]
