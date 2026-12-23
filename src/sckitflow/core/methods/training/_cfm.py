from __future__ import annotations

from typing import Any

import torch
from modelbinder.registry import component

from sckitflow._samplers import TimeSamplerConfig, UniformTimeSamplerConfig
from sckitflow.core._types import StepData
from sckitflow.core.methods._base import AbstractFlowMethod, TrainingMethodConfig
from sckitflow.core.methods._flow import Flow, FlowInputs
from sckitflow.data._dims import DataDimensions

__all__ = ["CFMTraining", "CFMTrainingConfig"]


class CFMTraining(AbstractFlowMethod):
    """Conditional Flow Matching training method.

    Constructed from the module, the flow configuration, and the data shape spec:

    .. code-block:: python

        flow = FlowConfig(source_role="none", path=AffinePathConfig(start=NoiseStartConfig())).build()
        method = CFMTraining(
            module,
            CFMTrainingConfig(),
            flow=flow,
            dims=dm.get_data_dimensionalities(adata),
        )
    """

    def __init__(
        self,
        module: torch.nn.Module,
        config: CFMTrainingConfig | None = None,
        *,
        dims: DataDimensions,
        flow: Flow,
    ) -> None:
        """Initializes CFM training.

        :param config: Training time sampler settings.
        :param flow: Shared initial distribution and probability path.
        :param dims: The shape spec of the data the module was built for. Its
            ``state_dim`` sizes the training latent.
        """
        super().__init__(module, dims=dims, initial_distribution=flow.path.start)
        flow.check_field(module)
        self.flow = flow
        self.config = CFMTrainingConfig() if config is None else config
        self.probability_path = flow.path
        self.time_sampler = self.config.time_sampler.build()

    def compute_loss(
        self, step_data: StepData, *, generator: torch.Generator, x0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """The flow-matching loss. Noise, time and path samples are drawn from ``generator``.

        ``x0`` replaces the draw from the flow's start, for a start already paired with the target.
        """
        inputs = FlowInputs.from_batch(step_data)
        x1 = step_data["target_state"]
        if x0 is None:
            shape = (x1.shape[0], self.dims.state_dim)
            x0 = self.flow.path.start.sample(
                inputs.source, shape, generator=generator, device=self.device, dtype=self.dtype
            )
        t = self.time_sampler((x0.shape[0],), generator=generator, device=x0.device, dtype=x0.dtype)
        xt, ut = self.probability_path.sample(t, x0, x1, generator=generator)
        vt = self.module(t, xt, condition_dict=inputs.conditions, source=self.field_source(inputs))
        loss = torch.nn.functional.mse_loss(vt, ut)
        return loss, {"loss": loss.detach()}  # a tensor: Lightning reads it back per logging interval, not per step


@component("sckitflow.training_method.cfm")
class CFMTrainingConfig(TrainingMethodConfig):
    """Conditional Flow Matching training."""

    time_sampler: TimeSamplerConfig = UniformTimeSamplerConfig()

    def build(self, module: torch.nn.Module, *, dims: DataDimensions, flow: Flow) -> CFMTraining:
        return CFMTraining(module, self, dims=dims, flow=flow)
