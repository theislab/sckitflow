from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, Protocol, TypedDict, TypeVar, Unpack

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from sckitflow.core.nn import NeuralVelocity

from sckitflow.data import mixins
from sckitflow.data.containers import BaseData

ShapeLike = Sequence[int] | torch.Size

TensorLike = torch.Tensor | np.ndarray

VfFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


MeanFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
DriftFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
SigmaFn = Callable[[torch.Tensor], torch.Tensor]
ScaleMethod = Literal["mean", "max", "median"] | float
LinCouplingMethod = Literal["exact", "sinkhorn", "partial", "unbalanced"]
QuadCouplingMethod = Literal["entropic_gromov_wasserstein", "entropic_fused_gromov_wasserstein"]
CostFN = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

MatchFnOut = tuple[TensorLike | None, TensorLike | None]


class MatchFn(Protocol):
    """Pairs source and target rows, as source and target indices; ``None`` leaves the batch unmatched.

    `Matcher` passes every argument by name, and the lin or the quad reps may be missing.
    """

    def __call__(
        self,
        *,
        source_lin: TensorLike | None,
        target_lin: TensorLike | None,
        source_quad: TensorLike | None,
        target_quad: TensorLike | None,
        generator: torch.Generator,
    ) -> MatchFnOut: ...

    # The built-in couplings also take ``return_matrix=True`` and then return the plan third; `Matcher` uses it to
    # log ``coupling_fallback``.


class SamplerFn(Protocol):
    """Samples a tensor of `shape` from `generator`, on the given device and dtype.

    `torch.rand` and `torch.randn` do not match it themselves (their overloaded
    signatures differ), so the defaults wrap them. ``device`` and ``dtype`` are named
    rather than swept into ``**kwargs`` so a caller that forgets to place the
    sample where the batch already is fails to type-check instead of silently
    allocating on the wrong device.
    """

    def __call__(
        self,
        shape: tuple[int, ...],
        *,
        generator: torch.Generator,
        device: torch.types.Device = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor: ...


NoiseType = Literal["scalar", "diagonal", "general", "additive"]
SDEType = Literal["ito", "stratonovich"]


ODEDynamics = TypeVar("ODEDynamics", bound="NeuralVelocity")
TimeStateDiffusion = Callable[[Tensor, Tensor], Tensor]
TimeDiffusion = Callable[[Tensor], Tensor]
Diffusion = TimeDiffusion | TimeStateDiffusion
SDEDynamics = tuple[ODEDynamics, Diffusion]
SolverDynamics = TypeVar("SolverDynamics", ODEDynamics, SDEDynamics)


class SolverConfig(NamedTuple):
    """Configuration extracted from solver parameters and kwargs."""

    source_on_device: Tensor
    time_on_device: Tensor
    remaining_kwargs: dict[str, Any]


class StepData(TypedDict, total=False):
    """Ready-to-consume batch of torch tensors for a single train/inference step.

    Built from one annbatch batch by the data loaders. Every field is optional; the
    source side stays ``None`` in the unpaired ("generate from noise") setting. Use
    :func:`new_step_data` to build an instance with every field defaulting to ``None``.

    A batch is one group. ``target_group_data`` holds what describes it -- the encodings of its group columns
    and categorical conditions -- as one row ``(1, c, d)`` that broadcasts to every observation. Every other
    tensor has one row per observation, ``n_obs`` of them; ``target_condition_data`` holds the continuous
    conditions.
    """

    target_state: torch.Tensor | None
    target_coupling_lin: torch.Tensor | None
    target_coupling_quad: torch.Tensor | None
    target_condition_data: BaseData | dict[str, torch.Tensor] | None
    target_group_data: BaseData | dict[str, torch.Tensor] | None
    # Target-side covariates not consumed by the model; carried through so the
    # prediction output (obs/obsm) can be rebuilt from `StepData` alone.
    target_response_data: BaseData | dict[str, torch.Tensor] | None
    source_state: torch.Tensor | None
    source_coupling_lin: torch.Tensor | None
    source_coupling_quad: torch.Tensor | None
    source_condition_data: BaseData | dict[str, torch.Tensor] | None
    source_group_data: BaseData | dict[str, torch.Tensor] | None
    # Each row's AnnData (its position in the loader's list, only with several) and row in it; set by
    # `Loader(return_index=True)`.
    target_dataset: torch.Tensor | None
    target_row: torch.Tensor | None
    source_dataset: torch.Tensor | None
    source_row: torch.Tensor | None
    # The group's ``group_by`` value tuple (its leaf), set by the data loaders.
    group: tuple | None
    n_obs: int | None


def new_step_data(**fields: Unpack[StepData]) -> StepData:
    """Builds a :class:`StepData` with every field present and defaulting to ``None``.

    Guarantees all keys exist so consumers can index (``step_data["source_state"]``)
    without guarding for missing keys.
    """
    data: StepData = {
        "target_state": None,
        "target_coupling_lin": None,
        "target_coupling_quad": None,
        "target_condition_data": None,
        "target_group_data": None,
        "target_response_data": None,
        "source_state": None,
        "source_coupling_lin": None,
        "source_coupling_quad": None,
        "source_condition_data": None,
        "source_group_data": None,
        "target_dataset": None,
        "target_row": None,
        "source_dataset": None,
        "source_row": None,
        "group": None,
        "n_obs": None,
    }
    data.update(fields)  # type: ignore[typeddict-item]
    return data


@dataclass(frozen=True)
class PredictionData:
    """Stores prediction data for Flow Models

    * X (B, D)
    * raw_samples (N, B, D) or None
    * traj (T, 1, B, D) or (T, N, B, D) or None. The second case only when samples is not None.
    """

    X: torch.Tensor
    raw_samples: torch.Tensor | None = None
    traj: torch.Tensor | None = None


@dataclass(frozen=True)
class MappedTensor(mixins.MappedTree):
    """"""  # noqa

    _REQUIRED_VALUE_TYPE: ClassVar[type[Any]] = torch.Tensor


@dataclass(frozen=True)
class TensorMixin(mixins.BatchMixin[str, torch.Tensor]):
    """"""  # noqa

    _REQUIRED_VALUE_TYPE: ClassVar[type[Any]] = torch.Tensor


def concatenate_predictions(preds: Collection[PredictionData]) -> PredictionData:
    """Merges per-group predictions into one, concatenating on the batch axis.

    A function rather than a classmethod: there is only one `PredictionData`, so
    the call site had to dispatch by hand -- ``type(preds[0]).concatenate(preds)``
    -- for a polymorphism that never existed.

    :param preds: One `PredictionData` per predicted group.
    :raises ValueError: If `preds` is empty, or its elements disagree on which
        optional fields they carry.
    """
    # ----  Early return if empty collection ----
    if len(preds) == 0:
        raise ValueError("Cannot concatenate empty collection")

    # ---- They must agree on which optional fields they carry ----
    for field in ("raw_samples", "traj"):
        present = {getattr(p, field) is not None for p in preds}
        if len(present) > 1:
            raise ValueError(f"all elements must agree on whether `{field}` is present.")

    # ---- Concatenate X, always on first dimension ----
    X = torch.cat([p.X for p in preds], dim=0)

    # --- Concatenate samples when provided ----
    raw_samples = [p.raw_samples for p in preds if p.raw_samples is not None]
    if raw_samples:
        raw_samples = torch.cat(raw_samples, dim=1)  # assuming [N, B, D] -> concat on B
    else:
        raw_samples = None

    # --- Concatenate trajectory when provided ----
    trajs = [p.traj for p in preds if p.traj is not None]
    if trajs:
        traj = torch.cat(trajs, dim=2)  # assuming [T, N, B, D] -> concat on B
    else:
        traj = None
    return PredictionData(X=X, raw_samples=raw_samples, traj=traj)
