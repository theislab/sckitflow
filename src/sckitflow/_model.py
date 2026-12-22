"""A model as its spec plus weights, in the Hugging Face Hub layout.

:class:`ModelConfig` is what a model *is*: the data schema it reads, its module, how it is trained and how it
predicts. How one training run goes (optimizer, seeds, batch size, steps, the split, where the data lives) is
the experiment's business and stays out, so a saved model loads with sckitflow alone.

A saved model is :mod:`modelbinder.pretrained`'s folder: ``config.json`` holds ``ModelConfig.to_spec()`` and
``module/model.safetensors`` the module's weights. Nothing is pickled. Share it with
``huggingface_hub.HfApi().upload_folder(repo_id=..., folder_path=path)`` and load it back by its repo id. A
model reads back under the package versions that saved it.

.. code-block:: python

    spec = ModelConfig(
        data=DataManagerConfig(...),
        module=NeuralVelocityConfig(),
        flow=FlowConfig(initial=IsotropicGaussianNoiseSamplerConfig()),
        training=CFMTrainingConfig(),
    )
    model = spec.build(adata)
    datamodule = FlowDataModule(model.manager, model.dims, adata, batch_size=256)
    plan = TrainingPlan(model.training_method, torch.optim.Adam(model.module.parameters()))
    lightning.Trainer(max_steps=1000).fit(plan, datamodule=datamodule)
    model.save_pretrained("./model")

    model = Model.from_pretrained("./model", adata)  # "./" keeps a missing folder from being looked up on the Hub
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modelbinder.pretrained import PretrainedConfig, load_modules
from modelbinder.registry import component

from sckitflow._predict_direct import predict_direct
from sckitflow.core.methods import (
    FlowConfig,
    InferenceMethodConfig,
    NoiseSamplerConfig,
    SupportsInference,
    SupportsTraining,
    TrainingMethodConfig,
)
from sckitflow.core.nn._config import ModuleConfig
from sckitflow.core.nn.fields._base import BaseNeuralFieldConfig
from sckitflow.data._manager import DataManager, DataManagerConfig
from sckitflow.data._sampling import selector_values
from sckitflow.data.conditions import SourceConditionConfig

if TYPE_CHECKING:
    import pandas as pd
    import torch
    from anndata import AnnData

    from sckitflow.core._types import VfFn
    from sckitflow.data._dims import DataDimensions
    from sckitflow.data._utils import AnnDataLike

__all__ = ["Model", "ModelConfig"]


@dataclass(frozen=True)
class Model:
    """A built model: the spec, its schema and the data's dims, the module and its methods."""

    spec: ModelConfig
    """The spec the model was built from."""
    manager: DataManager
    """The data schema, built from ``spec.data``."""
    dims: DataDimensions
    """The data's dimensions under that schema."""
    module: torch.nn.Module
    """The network, sized by ``dims``."""
    training_method: SupportsTraining
    """How the module is trained."""
    inference_method: SupportsInference | None
    """How the module predicts, or ``None`` if the spec has no inference method."""

    _condition_tables: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def predict(
        self,
        adata: AnnData | None = None,
        *,
        conditions: Mapping[str, Any] | pd.DataFrame | None = None,
        n_samples: int | None = None,
        batch_size: int | None = None,
        seed: int = 0,
        guidance: Callable[[VfFn, AnnData | None], VfFn] | None = None,
    ) -> AnnData:
        """Predict directly from input cells and requested conditions, without selecting training populations.

        :param adata: Input observations in model feature order. Omit for generation from noise.
        :param conditions: One condition or a table of them, each crossed with all inputs, even when lengths agree.
            Use group column names and target condition names. Unspecified values come from the input.
        :param n_samples: Draws per input and condition, or per condition without cells. Defaults to the
            inference method's count. A deterministic flow from a cell yields a single result.
        :param batch_size: Maximum input rows per call, or draws per call without cells.
        :param seed: Reproducible for the same input order, device and batching.
        :param guidance: Wrap the bound ODE velocity for each batch, given the field and the current
            input rows (or None). Use ``torch.enable_grad()`` inside the field for local derivatives.
        :returns: Individual draws in condition, input and sample order. The result is detached.
        """
        return predict_direct(
            self, adata, conditions=conditions, n_samples=n_samples, batch_size=batch_size, seed=seed, guidance=guidance
        )

    def save_pretrained(self, path: str | Path, *, overwrite: bool = False) -> None:
        """Writes the spec and the module's weights to the folder ``path``.

        A save that fails partway keeps the earlier one.

        :raises FileExistsError: If ``path`` holds a model and ``overwrite`` is `False`.
        :raises modelbinder.registry.PortabilityError: If the spec holds a live object, before anything is written.
        """
        self.spec.save_folder(path, {"module": self.module}, overwrite=overwrite)

    @classmethod
    def from_pretrained(cls, path_or_repo_id: str | Path, adata: AnnDataLike, *, revision: str | None = None) -> Model:
        """Rebuilds a model from a folder or a Hub repo id, sized by ``adata`` under the saved schema.

        :param revision: The Hub revision to load, for a repo id.
        :raises FileNotFoundError: If the folder holds no module weights.
        :raises pydantic.ValidationError: If the folder holds a spec other than a model's.
        """
        spec, folder = ModelConfig.load_folder(path_or_repo_id, revision=revision)
        model = spec.build(adata)
        load_modules(folder, {"module": model.module})
        return model


@component("sckitflow.model")
class ModelConfig(PretrainedConfig):
    """Everything portable about a model: what ``config.json`` holds."""

    data: DataManagerConfig
    """The schema. It says what each observation is, which flow into which, and where the split is read from."""
    module: ModuleConfig
    """Builds the module from the data's dims."""
    training: TrainingMethodConfig
    inference: InferenceMethodConfig | None = None
    flow: FlowConfig
    """Shared initial distribution and training path."""

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: a sckitflow model and how to load it."""
        return "---\nlibrary_name: sckitflow\n---\n\nLoad with `sckitflow.Model.from_pretrained(repo_id, adata)`.\n"

    def build(self, adata: AnnDataLike) -> Model:
        """The model, its module sized by ``adata`` under :attr:`data`."""
        manager = self.data.build()
        dims = manager.get_data_dimensionalities(adata)
        flow = self.flow.build()
        module = self.module.build(dims)
        needs_source = flow.requires_source or getattr(module, "requires_source", False)
        if needs_source and not selector_values(self.data.source):
            raise ValueError("This flow requires a source selector in the data configuration.")
        if (
            dims.source_state_dim is not None
            and not needs_source
            and isinstance(self.flow.initial, NoiseSamplerConfig)
            and isinstance(self.module, BaseNeuralFieldConfig)
            and not (
                self.module.condition_encoder
                and any(isinstance(c, SourceConditionConfig) for c in self.data.conditions.values())
            )
        ):
            raise ValueError("A noise start without source conditioning ignores the cross-space inputs.")
        training = self.training.build(module, dims=dims, flow=flow)
        inference = self.inference.build(module, dims=dims, flow=flow) if self.inference is not None else None
        return Model(
            self,
            manager,
            dims,
            module,
            training,
            inference,
            _condition_tables=manager.get_condition_tables(adata),
        )
