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

        flow = FlowConfig(initial=IsotropicGaussianNoiseSamplerConfig()).build()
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
        super().__init__(module, dims=dims, flow=flow)
        self.config = config or CFMTrainingConfig()
        self.probability_path = flow.config.path.build()
        self.time_sampler = self.config.time_sampler.build()

    def sample_endpoints(
        self, inputs: FlowInputs, target: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw the initial state conditional on the matched inputs. Keep each target with its context.

        A different endpoint coupling must preserve both marginals conditional on those inputs.
        Observation matching, when requested, has already happened before this call.
        """
        x0 = self.flow.sample(
            inputs, (target.shape[0], self.dims.state_dim), device=self.device, dtype=self.dtype, generator=generator
        )
        return x0, target

    def compute_loss(self, step_data: StepData, *, generator: torch.Generator) -> tuple[torch.Tensor, dict[str, Any]]:
        """The flow-matching loss. Noise, time and path samples are drawn from ``generator``."""
        inputs = FlowInputs.from_batch(step_data)
        x0, x1 = self.sample_endpoints(inputs, step_data["target_state"], generator=generator)
        t = self.time_sampler((x0.shape[0],), generator=generator, device=x0.device, dtype=x0.dtype)
        xt, ut = self.probability_path.sample(t, x0, x1, generator=generator)
        vt = self.module(t, xt, condition_dict=self.field_conditions(inputs))
        loss = torch.nn.functional.mse_loss(vt, ut)
        return loss, {"loss": loss.detach()}  # a tensor: Lightning reads it back per logging interval, not per step


@component("sckitflow.training_method.cfm")
class CFMTrainingConfig(TrainingMethodConfig):
    """Conditional Flow Matching training.

    Uniform times span [0, 1). Noisy Brownian bridges with zero terminal noise
    have infinite expected squared target velocity. For a standard Gaussian start,
    a positive ``GaussianBridgePathConfig.sigma_min`` gives finite endpoint velocities
    by smoothing the terminal distribution.
    """

    time_sampler: TimeSamplerConfig = UniformTimeSamplerConfig()

    def build(self, module: torch.nn.Module, *, dims: DataDimensions, flow: Flow) -> CFMTraining:
        return CFMTraining(module, self, dims=dims, flow=flow)
