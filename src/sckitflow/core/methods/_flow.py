"""Initial states and persistent context for a velocity field."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import torch
from modelbinder.registry import ComponentConfig, component

from sckitflow._samplers import NoiseSamplerConfig
from sckitflow.core._data_utils import get_tensor_dict_from_data
from sckitflow.core._types import StepData
from sckitflow.core.probability_paths._config import LinearPathConfig, PathConfig


@dataclass(frozen=True)
class FlowInputs:
    """Information available before integration. No target state is exposed to the initial distribution."""

    source: torch.Tensor | None
    conditions: dict[str, torch.Tensor]

    @classmethod
    def from_batch(cls, batch: StepData) -> FlowInputs:
        return cls(
            batch["source_state"],
            {
                **get_tensor_dict_from_data(batch["target_condition_data"]),
                **get_tensor_dict_from_data(batch.get("source_condition_data")),
                **get_tensor_dict_from_data(batch["target_group_data"]),
            },
        )


class InitialDistributionConfig(ComponentConfig):
    """Register a member to define a new initial law, including a conditional one."""

    requires_source: ClassVar[bool] = False

    deterministic: ClassVar[bool] = False

    @abstractmethod
    def build(self) -> Callable[..., torch.Tensor]:
        """Return a sampler accepting ``(inputs, shape, *, generator, device, dtype)``."""


def _from_source(inputs: FlowInputs, shape, *, generator, device, dtype) -> torch.Tensor:
    if inputs.source is None:
        raise ValueError("Source initialization requires source observations.")
    return inputs.source


@component("sckitflow.initial.source")
class SourceInitialConfig(InitialDistributionConfig):
    """Start at the observed source itself, in the same feature space as the target."""

    requires_source: ClassVar[bool] = True

    deterministic: ClassVar[bool] = True

    def build(self) -> Callable[..., torch.Tensor]:
        return _from_source


@component("sckitflow.flow")
class FlowConfig(ComponentConfig):
    """Initial distribution shared by training and prediction, and the path used for training."""

    initial: NoiseSamplerConfig | InitialDistributionConfig
    path: PathConfig = LinearPathConfig()

    def build(self) -> Flow:
        self.path.validate_initial(self.initial)
        return Flow(self, self.initial.build())


@dataclass(frozen=True)
class Flow:
    """Built once per model. The field declares whether it needs the original source."""

    config: FlowConfig
    initial: Callable[..., torch.Tensor]

    @property
    def requires_source(self) -> bool:
        law = self.config.initial
        return isinstance(law, InitialDistributionConfig) and law.requires_source

    @property
    def deterministic(self) -> bool:
        law = self.config.initial
        return isinstance(law, InitialDistributionConfig) and law.deterministic

    def sample(self, inputs: FlowInputs, shape: tuple[int, ...], *, generator, device, dtype) -> torch.Tensor:
        if self.requires_source and inputs.source is None:
            raise ValueError("This flow requires source observations.")
        law = self.config.initial
        if isinstance(law, NoiseSamplerConfig):
            args = (shape,)
        else:
            args = (inputs if law.requires_source else FlowInputs(None, inputs.conditions), shape)
        state = self.initial(*args, generator=generator, device=device, dtype=dtype)
        if state.shape != shape:
            raise ValueError(f"Expected initial state shape {shape}, got {tuple(state.shape)}.")
        return state
