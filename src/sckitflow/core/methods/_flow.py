"""How a flow uses the source cell and the path it follows, shared by training and prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from modelbinder.registry import ComponentConfig, component
from pydantic import model_validator

from sckitflow.core._data_utils import get_tensor_dict_from_data
from sckitflow.core._types import StepData
from sckitflow.core.probability_paths._config import PathConfig
from sckitflow.core.probability_paths._path import ProbabilityPath

SOURCE_ENCODER_ROLES = (
    'A source_encoder on the field needs source_role="condition", or "start" with SourceStartConfig(sigma > 0).'
)


@dataclass(frozen=True)
class FlowInputs:
    """A batch's source and conditions. The target state is never among them."""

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


@component("sckitflow.flow")
class FlowConfig(ComponentConfig):
    """How the flow uses the source cell and the path it follows, shared by training and prediction.

    ``"start"`` transports each source cell to a target, OT-CFM with an OT coupling. Its path starts with
    :class:`~sckitflow.core.probability_paths.SourceStartConfig`; with ``sigma`` set the field may also see the
    source through a ``source_encoder``.
    ``"condition"`` generates from noise and shows the field the matched source: GENOT.
    ``"none"`` generates from noise without a source. Without source cells, matched training pairs the noise with the target.
    ``"condition"`` and ``"none"`` start with :class:`~sckitflow.core.probability_paths.NoiseStartConfig`.
    """

    source_role: Literal["start", "condition", "none"]
    path: PathConfig

    @model_validator(mode="after")
    def _start_matches_role(self) -> FlowConfig:
        if self.path.build().start.from_source != (self.source_role == "start"):
            start = "SourceStartConfig" if self.source_role == "start" else "NoiseStartConfig"
            raise ValueError(f'source_role="{self.source_role}" needs a path that starts with {start}.')
        return self

    def build(self) -> Flow:
        return Flow(self, self.path.build())


@dataclass(frozen=True)
class Flow:
    config: FlowConfig
    path: ProbabilityPath

    def check_field(self, module: torch.nn.Module) -> None:
        """Raises unless ``module`` sees the source exactly when the role and start let it."""
        encoder = getattr(module, "has_source_encoder", False)
        if self.config.source_role == "condition" and not encoder:
            raise ValueError('source_role="condition" needs a source_encoder on the field.')
        if encoder and self.config.source_role == "none":
            raise ValueError(SOURCE_ENCODER_ROLES)
