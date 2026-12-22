from __future__ import annotations

import torch
from modelbinder.registry import component

from sckitflow.core.coupling._config import (
    CouplingConfig,
    FusedGromovWassersteinCouplingConfig,
    _LinearCouplingConfig,
    _QuadraticCouplingConfig,
)
from sckitflow.core.methods._base import MatchedTrainingMethod, Matcher, TrainingMethodConfig
from sckitflow.core.methods._flow import Flow
from sckitflow.data._dims import DataDimensions

__all__ = ["MatchedTrainingConfig"]


@component("sckitflow.training_method.matched")
class MatchedTrainingConfig(TrainingMethodConfig):
    """Pairs each batch with ``coupling``, then trains ``method`` on the pairs."""

    method: TrainingMethodConfig
    """The training method run on the matched batch, e.g. ``CFMTrainingConfig()``."""
    coupling: CouplingConfig
    """How source and target are paired, e.g. ``SinkhornCouplingConfig()``."""

    def build(self, module: torch.nn.Module, *, dims: DataDimensions, flow: Flow) -> MatchedTrainingMethod:
        _check_coupling_reps(self.coupling, dims)
        matcher = Matcher(self.coupling.build())
        return MatchedTrainingMethod(self.method.build(module, dims=dims, flow=flow), matcher)


def _check_coupling_reps(coupling: CouplingConfig, dims: DataDimensions) -> None:
    """Raise if the data manager does not name the reps ``coupling`` matches on.

    Temporary until couplings name their own reps (theislab/sckitflow#237).
    """
    present = {}  # the independent coupling reads only the row counts, so needs none
    if isinstance(coupling, _LinearCouplingConfig | FusedGromovWassersteinCouplingConfig):
        present["rep_lin"] = dims.source_lin_dim
    if isinstance(coupling, _QuadraticCouplingConfig):
        present |= {"source_rep_quad": dims.source_quad_dim, "target_rep_quad": dims.target_quad_dim}
    if missing := [field for field, dim in present.items() if dim is None]:
        raise ValueError(
            f"{type(coupling).__name__} matches on {', '.join(present)}, but the data manager names no "
            f"{', '.join(missing)}. Set it in `DataManagerConfig`."
        )
