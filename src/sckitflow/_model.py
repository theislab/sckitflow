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

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from modelbinder.pretrained import PretrainedConfig, load_modules
from modelbinder.registry import component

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

    from sckitflow.data._dims import DataDimensions
    from sckitflow.data._utils import AnnDataLike

__all__ = ["Model", "ModelConfig"]


class Model(NamedTuple):
    """A built model: the spec, its schema and the data's dims, the module and its methods."""

    spec: ModelConfig
    manager: DataManager
    dims: DataDimensions
    module: torch.nn.Module
    training_method: SupportsTraining
    inference_method: SupportsInference | None

    def save_pretrained(self, path: str | Path, *, overwrite: bool = False) -> None:
        """Writes the spec and the module's weights to the folder ``path``.

        A save that fails partway keeps the earlier one.

        :raises FileExistsError: If ``path`` holds a model and ``overwrite`` is `False`.
        :raises modelbinder.registry.PortabilityError: If the spec holds a live object, before anything is written.
        """
        self.spec.save_folder(path, {"module": self.module}, overwrite=overwrite)

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        adata: AnnDataLike,
        *,
        revision: str | None = None,
        subfolder: str | None = None,
    ) -> Model:
        """Rebuilds a model from a folder or a Hub repo id, sized by ``adata`` under the saved schema.

        :param revision: The Hub revision to load, for a repo id.
        :param subfolder: The folder inside ``path_or_repo_id`` that holds the model, e.g. ``"model"``.
        :raises FileNotFoundError: If the folder holds no module weights, or ``subfolder`` holds no ``config.json``.
        :raises pydantic.ValidationError: If the folder holds a spec other than a model's.
        """
        spec, folder = ModelConfig.load_folder(path_or_repo_id, revision=revision, subfolder=subfolder)
        model = spec.build(adata)
        load_modules(folder, {"module": model.module})
        return model


@component("sckitflow.model")
class ModelConfig(PretrainedConfig):
    """Everything portable about a model: what ``config.json`` holds."""

    data: DataManagerConfig
    """The schema: what each observation is, which flow into which, and where the split is read from."""
    module: ModuleConfig
    """Builds the module from the data's dims."""
    training: TrainingMethodConfig
    inference: InferenceMethodConfig | None = None

    def generate_model_card(self) -> str:
        """The folder's ``README.md``: a sckitflow model and how to load it."""
        return (
            "---\nlibrary_name: sckitflow\n---\n\nLoad with `sckitflow.Model.from_pretrained(repo_id, adata)`, "
            "adding `subfolder=` if this folder is inside the repo.\n"
        )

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
