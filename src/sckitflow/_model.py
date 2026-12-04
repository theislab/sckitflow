"""A model as its spec plus weights, in the Hugging Face Hub layout.

:class:`ModelConfig` is what a model *is*: the data schema it reads, its module, how it is trained and how it
predicts. How one training run goes (optimizer, seeds, batch size, steps, the split, where the data lives) is
the experiment's business and stays out, so a saved model loads with sckitflow alone.

A saved model is :mod:`modelbinder.pretrained`'s folder: ``config.json`` holds ``ModelConfig.to_spec()`` and
``module/model.safetensors`` the module's weights. Nothing is pickled. Share it with
``huggingface_hub.HfApi().upload_folder(repo_id=..., folder_path=path)`` and load it back by its repo id. A
model reads back under the package versions that saved it.

.. code-block:: python

    spec = ModelConfig(data=DataManagerConfig(...), module=NeuralVelocityConfig(), training=CFMTrainingConfig())
    model = spec.build(adata)
    datamodule = FlowDataModule(model.manager, model.dims, adata, batch_size=256)
    plan = TrainingPlan(model.training_method, torch.optim.Adam(model.module.parameters()))
    lightning.Trainer(max_steps=1000).fit(plan, datamodule=datamodule)
    model.save_pretrained("./model")

    model = Model.from_pretrained("./model", adata)  # "./" keeps a missing folder from being looked up on the Hub
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from modelbinder.pretrained import PretrainedConfig, load_modules
from modelbinder.registry import component

from sckitflow._predict import predict_adata
from sckitflow.core.methods._base import (
    InferenceMethodConfig,
    SupportsInference,
    SupportsTraining,
    TrainingMethodConfig,
)
from sckitflow.core.nn._config import ModuleConfig
from sckitflow.data._manager import DataManager, DataManagerConfig

if TYPE_CHECKING:
    import torch
    from anndata import AnnData

    from sckitflow.core._types import PredictionData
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

    def save_pretrained(self, path: str | Path, *, overwrite: bool = False) -> None:
        """Writes the spec and the module's weights to the folder ``path``.

        A save that fails partway keeps the earlier one.

        :raises FileExistsError: If ``path`` holds a model and ``overwrite`` is `False`.
        :raises modelbinder.registry.PortabilityError: If the spec holds a live object, before anything is written.
        """
        self.spec.save_folder(path, {"module": self.module}, overwrite=overwrite)

    def predict(
        self,
        adata: AnnDataLike,
        *,
        return_raw: bool = False,
        aggregate: Literal["samples", "mean"] = "samples",
        max_per_group: int | None = None,
        require_target_state: bool = True,
        control_values_dict: dict[str, str] | None = None,
        matched_keys: Mapping[tuple, tuple] | None = None,
        predict_kwargs: dict[str, Any] | None = None,
        seed: int = 0,
        batch_size: int | None = None,
    ) -> AnnData | tuple[AnnData, PredictionData]:
        """Predicts over ``adata``, one deterministic pass per group, into one `AnnData`.

        A plain pass rather than ``Trainer.predict``: predicting needs no loop machinery, and our eval loader
        cannot shard, so multi-device prediction would silently duplicate rows. For a prediction writer or
        multi-device, drive `~sckitflow.training.TrainingPlan.predict_step` through a `lightning.Trainer`
        instead, passing ``dataloaders=model.manager.get_eval_loader(adata, ...)``.

        :param adata: The input adata carrying the metadata to predict over, or several read as one dataset.
        :param return_raw: If ``True``, also return the concatenated `PredictionData`.
        :param aggregate: With several samples per input row (``n_samples``), ``"samples"`` returns one row per
            (input row, sample), the row's obs repeated and the sample's index in ``obs["sample_idx"]``.
            ``"mean"`` returns one row per input row holding the mean over samples, with every sample in
            ``obsm["raw_samples"]``. With one sample per row both give the same output. When predictions flow
            from (or are conditioned on) source cells, ``obs["source_obs_name"]`` names each row's source cell.
        :param max_per_group: Per-group cap on observations, forwarded to the eval loader.
        :param require_target_state: Whether ``adata`` must carry a target state representation.
        :param control_values_dict: Mapping from each condition level to its control value.
        :param matched_keys: ``{source group key: target group key}`` pairs for fixed matching.
        :param predict_kwargs: Forwarded to the inference method's ``predict``.
        :param seed: Each group's noise comes from generators derived from it and the group's position,
            keyed as in :meth:`~sckitflow.training.TrainingPlan.predict_step`, so both predict alike.
        :param batch_size: At most this many observations per ``predict`` call; a larger group is split into
            consecutive batches whose predictions are concatenated back, so the output has the same rows. Bounds
            the forward pass memory. Batch ``j`` of group ``i`` draws its noise from the generators keyed
            ``(j, i)``, so the first batch matches the unsplit run and the rest draw their own. ``None`` predicts
            each group in one call.
        :raises ValueError: If the model has no inference method.
        """
        if self.inference_method is None:
            raise ValueError("This model has no inference method; set `inference` in its `ModelConfig` to predict.")
        return predict_adata(
            self.manager,
            self.dims,
            self.inference_method,
            adata,
            return_raw=return_raw,
            aggregate=aggregate,
            max_per_group=max_per_group,
            require_target_state=require_target_state,
            control_values_dict=control_values_dict,
            matched_keys=matched_keys,
            predict_kwargs=predict_kwargs,
            seed=seed,
            batch_size=batch_size,
        )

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

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: a sckitflow model and how to load it."""
        return "---\nlibrary_name: sckitflow\n---\n\nLoad with `sckitflow.Model.from_pretrained(repo_id, adata)`.\n"

    def build(self, adata: AnnDataLike) -> Model:
        """The model, its module sized by ``adata`` under :attr:`data`."""
        manager = self.data.build()
        dims = manager.get_data_dimensionalities(adata)
        module = self.module.build(dims)
        return Model(
            self,
            manager,
            dims,
            module,
            self.training.build(module, dims=dims),
            self.inference.build(module, dims=dims) if self.inference is not None else None,
        )
