"""The `lightning.pytorch` module that runs a sckitflow training method.

Everything a training run needs -- the loop, the backward pass, optimizer
stepping, the progress bar, device placement, validation cadence, logging,
checkpointing -- comes from Lightning. This file only says what one step is.
"""

import copy
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypedDict

import lightning.pytorch as pl
import torch

from sckitflow._predict import _prediction_batch, prediction_record
from sckitflow._random import PREDICT, TRAIN, VALIDATE, generators
from sckitflow.core._types import StepData
from sckitflow.core.methods._base import SupportsInference, SupportsTraining

__all__ = ["TrainingPlan", "ValidationOutput"]


class ValidationOutput(TypedDict):
    """Validation results for Lightning's ``on_validation_batch_end``.

    ``preds`` contains all draws in sample-major order, with transforms applied as for
    scoring. ``target`` contains the transformed observations once. ``group`` follows
    the loader's target group columns. When sources exist, ``source_index`` indexes
    the batch's source state, row or dataset tensors in prediction order. It is
    absent (``None``) if the prediction count changes. Transforms must preserve
    row order for this mapping to apply.
    """

    val_name: str
    group: tuple | None
    preds: torch.Tensor
    target: torch.Tensor
    source_index: torch.Tensor | None


class TrainingPlan(pl.LightningModule):
    """Runs a `SupportsTraining` method, and optionally scores a `SupportsInference` one.

    Hand it to a ``lightning.Trainer``:

    .. code-block:: python

        flow = FlowConfig(initial=IsotropicGaussianNoiseSamplerConfig()).build()
        plan = TrainingPlan(CFMTraining(module, dims=dims, flow=flow), torch.optim.Adam(module.parameters()))
        pl.Trainer(max_steps=1000).fit(plan, train_loader)

    :param training_method: The method whose `compute_loss` is one training step.
    :param optimizer: An already-built optimizer over the method's module.
        Taken rather than configured, so there is no optimizer factory here.
        May be `None` for a plan used only to predict, which never asks for one.
    :param lr_scheduler: Optional scheduler for that optimizer.
    :param lr_scheduler_interval: ``"step"`` or ``"epoch"``; how often Lightning
        steps the scheduler.
    :param inference_method: The method used for validation. Without it validation skips prediction.
    :param metrics: ``{name: torchmetrics.Metric}`` scored on every validation
        batch, with one copy per validation set. Registered as submodules, so
        Lightning moves them. Validation predicts only when there are metrics,
        and callbacks then receive a ``ValidationOutput``.
    :param val_names: Names of the validation sets, positionally matching the
        ``val_dataloaders`` handed to ``lightning.Trainer``. Lightning
        identifies those by index; metrics are logged under a name.
    :param pred_transform: Optional callable applied to predictions before scoring.
    :param target_transform: Optional callable applied to targets before scoring.
    :param predict_kwargs: Forwarded to the inference method's ``predict``.
    :param seed: Every random draw of training, validation and prediction comes from generators derived
        from it and the step, so nothing reads the global RNG. Training draws differ per rank and
        micro-batch; validation and prediction draw the same noise every epoch.
    """

    def __init__(
        self,
        training_method: SupportsTraining,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        lr_scheduler_interval: str = "step",
        inference_method: SupportsInference | None = None,
        metrics: Mapping[str, torch.nn.Module] | None = None,
        val_names: Sequence[str] = ("val",),
        pred_transform: Callable[[Any], Any] | None = None,
        target_transform: Callable[[Any], Any] | None = None,
        predict_kwargs: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.training_method = training_method
        # batches matched at random because the OT plan was degenerate, summed on device and read once per epoch
        self._fallbacks: torch.Tensor | int = 0
        self._matched = 0
        self.inference_method = inference_method
        # Registers the method's parameters with Lightning, which is what makes
        # optimizer wiring, device placement and train/eval mode work.
        self.module = training_method.module
        self._val_names = list(val_names)
        # one copy per validation set, so sets are scored apart; `ModuleDict` so they ride along to the accelerator
        self.metrics = (
            torch.nn.ModuleDict(
                {val: torch.nn.ModuleDict({k: copy.deepcopy(m) for k, m in metrics.items()}) for val in self._val_names}
            )
            if metrics
            else None
        )
        self._scored: set[str] = set()  # validation sets that saw a batch this epoch

        self._optimizer = optimizer
        self._lr_scheduler = lr_scheduler
        self._lr_scheduler_interval = lr_scheduler_interval
        self._pred_transform = pred_transform
        self._target_transform = target_transform
        self._predict_kwargs = {} if predict_kwargs is None else predict_kwargs
        self.seed = seed

    def training_step(self, batch: StepData, batch_idx: int) -> torch.Tensor:
        # `global_step` counts optimizer steps, so `batch_idx` tells apart the micro-batches of one step
        # under gradient accumulation and `global_rank` the ranks; Lightning restores both on resume.
        key = (TRAIN, self.global_rank, self.global_step, batch_idx)
        generator = generators(self.seed, *key, device=self.device)
        loss, metrics = self.training_method.compute_loss(batch, generator=generator)
        self.log_dict(metrics, on_step=True, prog_bar=True)
        if "coupling_fallback" in metrics:
            self._fallbacks = self._fallbacks + metrics["coupling_fallback"]
            self._matched += 1
        return loss

    def on_train_epoch_end(self) -> None:
        """Warns once per epoch if batches were matched at random: one host read per epoch, not per step."""
        n = int(self._fallbacks) if self._matched else 0
        if n:
            warnings.warn(
                f"{n} of {self._matched} training batches in epoch {self.current_epoch} fell back to random pairs: "
                "the OT plan was non-finite or all zero. Scale the cost (`scale_cost='mean'`) or raise `epsilon`.",
                RuntimeWarning,
                stacklevel=2,
            )
        self._fallbacks, self._matched = 0, 0

    def validation_step(self, batch: StepData, batch_idx: int, dataloader_idx: int = 0) -> ValidationOutput | None:
        """Share a single prediction between validation metrics and callbacks."""
        if self.inference_method is None or self.metrics is None:
            return None

        generator = generators(self.seed, VALIDATE, dataloader_idx, batch_idx, device=self.device)
        inputs = _prediction_batch(self.inference_method, batch)
        preds = self.inference_method.predict(inputs, generator=generator, **self._predict_kwargs)
        # score every sample, not their mean: the metrics compare distributions, and a mean over samples shrinks one
        samples = getattr(preds, "raw_samples", None)
        preds = getattr(preds, "X", preds) if samples is None else samples.reshape(-1, samples.shape[-1])
        targets = batch["target_state"]
        if self._pred_transform is not None:
            preds = self._pred_transform(preds)
        if self._target_transform is not None:
            targets = self._target_transform(targets)

        val_name = self._val_names[dataloader_idx]
        preds, targets = torch.as_tensor(preds), torch.as_tensor(targets)
        source_index = None
        if (source := batch.get("source_state")) is not None:
            draws = 1 if samples is None else samples.shape[0]
            if preds.ndim > 0 and len(preds) == draws * len(source):
                source_index = torch.arange(len(source), device=source.device).repeat(draws)
        if self.metrics is not None:
            for metric in self.metrics[val_name].values():
                metric.update(preds, targets)
            self._scored.add(val_name)
        return ValidationOutput(
            val_name=val_name,
            group=batch.get("target_group_key"),
            preds=preds,
            target=targets,
            source_index=source_index,
        )

    def on_validation_epoch_end(self) -> None:
        scored, self._scored = self._scored, set()
        for val_name in scored:  # empty unless there are metrics and an inference method
            for name, metric in self.metrics[val_name].items():  # pyright: ignore[reportOptionalSubscript]
                if not self.trainer.sanity_checking:
                    self.log(f"{val_name}/{name}", metric.compute())
                metric.reset()

    def predict_step(self, batch: tuple[StepData, tuple], batch_idx: int, dataloader_idx: int = 0) -> dict[str, Any]:
        """Predicts one group and shapes it for reassembly.

        The predict loader yields ``(step_data, leaf)``; ``leaf`` is the group's
        ``group_by`` value tuple, which is what the output ``obs`` is rebuilt
        from. The per-batch obsm extraction happens here so the batch itself
        does not have to be held until the end of the run.

        :returns: ``{"preds", "obs", "obsm"}``, consumed by
            :func:`~sckitflow._predict.predictions_to_adata`.
        """
        if self.inference_method is None:
            raise ValueError("this plan has no inference method: pass one to `TrainingPlan(...)`.")
        step_data, leaf = batch
        step_data = _prediction_batch(self.inference_method, step_data)
        generator = generators(self.seed, PREDICT, dataloader_idx, batch_idx, device=self.device)
        preds = self.inference_method.predict(step_data, generator=generator, **self._predict_kwargs)
        return prediction_record(self.trainer.predict_dataloaders, step_data, leaf, preds)

    def configure_optimizers(self) -> Any:
        if self._optimizer is None:
            raise ValueError("this plan was built without an optimizer, so it can only predict.")
        if self._lr_scheduler is None:
            return self._optimizer
        return {
            "optimizer": self._optimizer,
            "lr_scheduler": {"scheduler": self._lr_scheduler, "interval": self._lr_scheduler_interval},
        }
