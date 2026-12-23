from __future__ import annotations

from typing import Any

import torch
from modelbinder.registry import component

from sckitflow.core._data_utils import (
    get_tensor_dict_from_data,
)
from sckitflow.core._types import StepData
from sckitflow.core.methods._base import AbstractFlowMethod, FlowMethodConfig, TrainingMethodConfig
from sckitflow.data._dims import DataDimensions

__all__ = ["CFMTraining", "CFMTrainingConfig"]


class CFMTraining(AbstractFlowMethod):
    """Conditional Flow Matching training method.

    Constructed from the module, the flow configuration, and the data shape spec:

    .. code-block:: python

        method = CFMTraining(
            module,
            CFMTrainingConfig(probability_path=AffinePathConfig(...)),
            dims=dm.get_data_dimensionalities(adata),
        )
    """

    def __init__(
        self,
        module: torch.nn.Module,
        config: CFMTrainingConfig | None = None,
        *,
        dims: DataDimensions,
    ) -> None:
        """Initializes CFM training.

        :param config: The flow settings; ``None`` takes every default.
        :param dims: The shape spec of the data the module was built for. Its
            ``state_dim`` sizes the training latent.
        """
        self.config = CFMTrainingConfig() if config is None else config
        super().__init__(module, self.config, dims=dims)

    def compute_loss(self, step_data: StepData, *, generator: torch.Generator) -> tuple[torch.Tensor, dict[str, Any]]:
        """The flow-matching loss. Noise, time and path samples are drawn from ``generator``."""
        target = step_data["target_state"]
        source = step_data["source_state"]

        cond = {
            **get_tensor_dict_from_data(step_data["target_condition_data"]),
            **get_tensor_dict_from_data(step_data.get("source_condition_data")),
            **get_tensor_dict_from_data(step_data["target_group_data"]),
        }

        # Device and dtype come from the module, which is what will consume the tensor.
        shape = (target.shape[0], self.dims.state_dim)
        latent = self.probability_path.start.sample(
            source, shape, generator=generator, device=self.device, dtype=self.dtype
        )
        batch_size = latent.shape[0]

        t = self.time_sampler((batch_size,), generator=generator, device=latent.device, dtype=latent.dtype)

        xt, ut = self.probability_path.sample(t, latent, target, generator=generator)

        vt = self.module(t, xt, condition_dict=cond, source=source)
        loss = torch.nn.functional.mse_loss(vt, ut)
        return loss, {"loss": loss.detach()}  # a tensor: Lightning reads it back per logging interval, not per step


@component("sckitflow.training_method.cfm")
class CFMTrainingConfig(FlowMethodConfig, TrainingMethodConfig):
    """Conditional Flow Matching training."""

    def build(self, module: torch.nn.Module, *, dims: DataDimensions) -> CFMTraining:
        return CFMTraining(module, self, dims=dims)
