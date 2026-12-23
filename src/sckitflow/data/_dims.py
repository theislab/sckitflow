from dataclasses import dataclass, field

import pandas as pd

__all__ = ["DataDimensions"]


@dataclass(frozen=True)
class DataDimensions:
    state_dim: int
    feature_names: pd.Index
    condition_reps_dims: dict[str, int] | None
    condition_continuous_dims: dict[str, int] | None
    response_reps_dims: dict[str, int] | None
    response_continuous_dims: dict[str, int] | None
    source_lin_dim: int | None
    source_quad_dim: int | None
    target_lin_dim: int | None
    target_quad_dim: int | None
    source_state_dim: int | None = None
    """The width of the sources' own state rep (``DataManagerConfig.source_sample_rep``). ``None``: the sources share
    the targets' state, ``state_dim``."""
    source_feature_names: pd.Index | None = None
    """Ordered input markers for a separate source layer. Embeddings have no marker axis."""
    condition_feature_names: dict[str, pd.Index] = field(default_factory=dict)
    """Ordered markers for conditions read from X or a layer."""
    has_source: bool = False
    """Whether ``DataManagerConfig.source`` selects source cells."""
