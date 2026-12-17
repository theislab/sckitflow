"""The `lightning.pytorch` data module: schema plus an ``AnnData`` becomes loaders."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import lightning.pytorch as pl
import pandas as pd
import torch

from sckitflow.data._dims import DataDimensions
from sckitflow.data._manager import DataManager, DataManagerConfig
from sckitflow.data._utils import AnnDataLike

if TYPE_CHECKING:
    from sckitflow.data._loader import Loader
    from sckitflow.data._manager import LoaderKwargs

__all__ = ["FlowDataModule"]


class FlowDataModule(pl.LightningDataModule):
    """Streams ``StepData`` for training and validation, one loader per split.

    The data half of a run: it owns the schema (:class:`~sckitflow.data.DataManager`) and the
    dimensionalities derived from it, and turns them plus an ``AnnData`` into
    loaders. Training itself is a :class:`~sckitflow.training.TrainingPlan` and a
    ``lightning.Trainer``; neither needs to know how a batch was assembled.

    .. code-block:: python

        dm = DataManagerConfig(target_sample_rep=A.X, categorical_conditions=..., groups=..., split_by="split").build()
        dmod = FlowDataModule.from_adata(adata, dm)
        module = NeuralVelocityConfig().build(dmod.data_dims)
        plan = TrainingPlan(CFMTraining(module, dims=dmod.data_dims), torch.optim.Adam(module.parameters()))
        pl.Trainer(max_steps=1000).fit(plan, datamodule=dmod)

    The schema rides along in the Lightning checkpoint: `state_dict` is written
    into it by ``Trainer.save_checkpoint`` and read back by
    :meth:`load_from_checkpoint`, so weights and schema travel in one file.

    :param dm: The fitted data manager describing the data schema.
    :param data_dims: The dimensionalities derived from the registration data.
    :param adata: The annotated data object to stream, or several read as one dataset. Fixed for the module's
        life: streaming other data means building another module, which is cheap.
        ``None`` only for a schema-only module, e.g. to read its dimensionalities.
    :param train_split: The split value whose loader drives optimization.
    :param val_splits: The split values validated on, in this order. ``None`` validates on every other split,
        e.g. a held-out ``test`` split too; pass ``("val",)`` to keep it out.
    :param test_split: Optional split reserved for ``trainer.test`` and excluded from validation.
    :param n_train_steps: Batches the training loader yields per epoch; the
        ``Trainer`` decides how many are actually consumed.
    :param batch_size: Observations per streamed batch.
    :param dtype: The dtype every streamed tensor is built with. Must match the
        module's, or the forward pass fails on a dtype mismatch -- coercing the
        batch downstream would only hide that. Defaults to ``torch.float32``,
        torch's own default for module parameters.
    :param loader_kwargs: Options forwarded to every streaming loader. A
        ``device`` here is honoured but not needed: batches are built on CPU and
        Lightning moves them to the accelerator.
    """

    def __init__(
        self,
        dm: DataManager,
        data_dims: DataDimensions,
        adata: AnnDataLike | None = None,
        *,
        train_split: str = "train",
        val_splits: Sequence[str] | None = None,
        test_split: str | None = None,
        n_train_steps: int = 100_000,
        batch_size: int = 128,
        dtype: torch.dtype = torch.float32,
        loader_kwargs: LoaderKwargs | None = None,
    ) -> None:
        super().__init__()
        self._dtype = dtype
        self._dm = dm
        self._data_dims = data_dims
        self._adata = adata
        self._train_split = train_split
        self._val_splits = None if val_splits is None else list(val_splits)
        if test_split is not None and (test_split == train_split or test_split in (val_splits or ())):
            raise ValueError(f"test_split {test_split!r} must be held out of training and validation.")
        self._test_split = test_split
        self._n_train_steps = n_train_steps
        self._batch_size = batch_size
        self._loader_kwargs = dict(loader_kwargs or {})
        self._loaders: dict[str, Loader] | None = None

    @classmethod
    def from_adata(
        cls,
        adata: AnnDataLike,
        dm: DataManager,
        *,
        train_split: str = "train",
        val_splits: Sequence[str] | None = None,
        test_split: str | None = None,
        n_train_steps: int = 100_000,
        batch_size: int = 128,
        dtype: torch.dtype = torch.float32,
        loader_kwargs: LoaderKwargs | None = None,
    ) -> FlowDataModule:
        """Derives the data dimensionalities of ``adata`` under ``dm``'s schema.

        Any preprocessing of the state representation must already have been
        applied by the caller.
        """
        return cls(
            dm,
            dm.get_data_dimensionalities(adata),
            adata,
            train_split=train_split,
            val_splits=val_splits,
            test_split=test_split,
            n_train_steps=n_train_steps,
            batch_size=batch_size,
            dtype=dtype,
            loader_kwargs=loader_kwargs,
        )

    # ---------------- Lightning hooks ----------------
    def setup(self, stage: str | None = None) -> None:
        """Builds one loader per split. Called by Lightning before fitting."""
        if self._loaders is not None:
            return
        if self._adata is None:
            raise ValueError("no `adata`: this module only holds a schema; build one with `adata`.")

        kwargs = dict(self._loader_kwargs)
        kwargs.setdefault("to", None)
        kwargs.setdefault("batch_size", self._batch_size)
        # Build the batch in the module's dtype. Without this the loader emits the
        # AnnData's native dtype (often float64) against a float32 module.
        kwargs.setdefault("dtype", self._dtype)
        self._loaders = self._dm.get_dataloaders(self._adata, **kwargs)
        if self._train_split not in self._loaders:
            raise KeyError(
                f"train split {self._train_split!r} has no loader; available splits: {list(self._loaders)}. "
                "(A split with only control groups produces no loader.)"
            )
        if missing := [s for s in self._val_splits or () if s not in self._loaders]:
            raise KeyError(f"validation splits {missing} have no loader; available splits: {list(self._loaders)}.")

    def train_dataloader(self) -> Loader:
        self.setup()
        return self._loaders[self._train_split].set_n_iters(self._n_train_steps)

    def val_dataloader(self) -> list[Loader]:
        """One loader per validation split, positionally matching :attr:`~sckitflow.data.FlowDataModule.val_names`."""
        return [self._loaders[split] for split in self.val_names]

    def test_dataloader(self) -> Loader:
        """Loader for the explicitly held-out split."""
        self.setup()
        if self._test_split is None:
            raise ValueError("Set test_split to the held-out split before calling trainer.test().")
        if self._test_split not in self._loaders:
            raise KeyError(f"test split {self._test_split!r} has no loader; available splits: {list(self._loaders)}.")
        return self._loaders[self._test_split]

    # ---------------- Serialization ----------------
    def state_dict(self) -> dict[str, Any]:
        """The schema, for the Lightning checkpoint.

        The ``AnnData`` and the built loaders are deliberately left out: a
        checkpoint should not carry the dataset. Pass it to
        :meth:`load_from_checkpoint`.
        """
        return {
            "dm": self._dm.config.to_spec(),
            "data_dims": {**dataclasses.asdict(self._data_dims), "feature_names": list(self._data_dims.feature_names)},
            "train_split": self._train_split,
            "test_split": self._test_split,
            "val_splits": self._val_splits,
            "n_train_steps": self._n_train_steps,
            "batch_size": self._batch_size,
            "dtype": self._dtype,
            "loader_kwargs": self._loader_kwargs,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._dm, self._data_dims = _schema_from_state(state_dict)
        self._test_split = state_dict.get("test_split")
        self._train_split = state_dict["train_split"]
        self._val_splits = state_dict.get("val_splits")  # absent from checkpoints before it existed
        self._n_train_steps = state_dict["n_train_steps"]
        self._batch_size = state_dict["batch_size"]
        self._dtype = state_dict["dtype"]
        self._loader_kwargs = state_dict["loader_kwargs"]
        self._loaders = None

    @classmethod
    def load_from_checkpoint(cls, filepath: str, adata: AnnDataLike | None = None) -> FlowDataModule:
        """Rebuilds the data module from the schema stored in a Lightning checkpoint.

        Overrides Lightning's, which rebuilds from saved hyperparameters: the schema here is the state itself.
        """
        ckpt = torch.load(filepath, weights_only=True, map_location="cpu")  # plain data, nothing unpickled
        # Lightning files the data module state under its class `__qualname__`.
        try:
            state = ckpt[cls.__qualname__]
        except KeyError as e:
            raise KeyError(
                f"{filepath} carries no {cls.__qualname__} state; it was saved by a `Trainer` "
                "that was not given `datamodule=`."
            ) from e

        streaming = ("train_split", "n_train_steps", "batch_size", "dtype", "loader_kwargs")
        return cls(
            *_schema_from_state(state),
            adata,
            val_splits=state.get("val_splits"),
            test_split=state.get("test_split"),
            **{k: state[k] for k in streaming},
        )

    # ---------------- Accessors ----------------
    @property
    def dm(self) -> DataManager:
        """The fitted data manager."""
        return self._dm

    @property
    def data_dims(self) -> DataDimensions:
        """The data dimensionalities derived from the registration data."""
        return self._data_dims

    @property
    def dtype(self) -> torch.dtype:
        """The dtype every streamed tensor is built with."""
        return self._dtype

    @property
    def adata(self) -> AnnDataLike | None:
        """The streamed annotated data object, if any."""
        return self._adata

    @property
    def val_names(self) -> list[str]:
        """Names of the validation splits, in `val_dataloader` order."""
        self.setup()
        if self._val_splits is not None:
            return list(self._val_splits)
        return [split for split in self._loaders if split not in (self._train_split, self._test_split)]


def _schema_from_state(state: dict[str, Any]) -> tuple[DataManager, DataDimensions]:
    """The data manager and dimensionalities a :meth:`FlowDataModule.state_dict` holds."""
    dims = state["data_dims"]
    return (
        DataManagerConfig.from_spec(state["dm"]).build(),
        DataDimensions(**{**dims, "feature_names": pd.Index(dims["feature_names"])}),
    )
