"""Core method abstractions and shared implementation.

The two structural contracts (``SupportsTraining`` / ``SupportsInference``), their config families,
and the shared ``AbstractFlowMethod`` that stores a module, its shape spec and the shared flow.
"""

import abc
import inspect
from typing import Any, Protocol, runtime_checkable

import torch
from modelbinder.registry import ComponentConfig

from sckitflow.core._data_utils import subscript_step_data
from sckitflow.core._types import MatchFn, PredictionData, StepData
from sckitflow.core.coupling._coupling import degenerate_plan
from sckitflow.core.methods._flow import Flow, FlowInputs, SourceInitialConfig
from sckitflow.data._dims import DataDimensions

__all__ = [
    # The two contracts
    "SupportsTraining",
    "SupportsInference",
    # Code reuse for implementations -- not contracts.
    "AbstractMethod",
    "AbstractFlowMethod",
    # Config families
    "TrainingMethodConfig",
    "InferenceMethodConfig",
    # Matching
    "BaseMatcher",
    "Matcher",
    # Matched training
    "MatchedTrainingMethod",
]


# -------------------- The two contracts --------------------
@runtime_checkable
class SupportsTraining(Protocol):
    """A module to train, its shape spec, plus `compute_loss`."""

    @property
    def module(self) -> torch.nn.Module: ...

    @property
    def dims(self) -> DataDimensions: ...

    def compute_loss(
        self, step_data: StepData, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, dict[str, Any]]: ...


@runtime_checkable
class SupportsInference(Protocol):
    """A module to run, its shape spec, plus `predict`."""

    @property
    def module(self) -> torch.nn.Module: ...

    @property
    def dims(self) -> DataDimensions: ...

    def predict(self, step_data: StepData, *, generator: torch.Generator) -> PredictionData: ...


class TrainingMethodConfig(ComponentConfig):
    """Family base for anything that configures a training method."""

    def build(self, module: torch.nn.Module, *, dims: DataDimensions, flow: Flow) -> SupportsTraining:
        """The training method around ``module``, for the given data shape."""
        raise NotImplementedError


class InferenceMethodConfig(ComponentConfig):
    """Family base for anything that configures an inference method."""

    def build(self, module: torch.nn.Module, *, dims: DataDimensions, flow: Flow) -> SupportsInference:
        """The inference method around ``module``, for the given data shape."""
        raise NotImplementedError


# -------------------- Shared implementation --------------------
def _placement_of(module: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    """Where a tensor this method allocates has to live, given its module.

    Read off the module's first parameter: Lightning places parameters, not the
    tensors a method draws, so the parameters are the reference for anything new.
    A parameterless module has no placement of its own -- and cannot be on a GPU,
    since there would be nothing to move -- so CPU / float32 is the default.

    Deliberately not cached: Lightning moves the module inside ``Trainer.fit`` /
    ``.predict``, after the method was constructed. Reading the parameter on each
    call is what keeps the placement in sync with the module's current state.
    """
    first = next(iter(module.parameters()), None)
    if first is None:
        return torch.device("cpu"), torch.float32
    return first.device, first.dtype


class AbstractMethod:
    """Holds the neural module a method is built on, and the shape spec it was built for.

    Purely for code reuse between implementations -- never type-test against this,
    use `SupportsTraining` / `SupportsInference`.

    Construction has no side effects: the module is stored as given, never moved
    or retyped, so handing one module to a training and an inference method is
    safe. Placement is the caller's -- ``module.to(device, dtype)`` before
    constructing, and ``module.train(mode)`` to switch modes. Inside
    `compute_loss` / `predict`, `dims` is the reference for *shape* and
    `device` / `dtype` (read live off the module) are the reference for
    *placement of anything the method allocates*.
    """

    def __init__(self, module: torch.nn.Module, *, dims: DataDimensions) -> None:
        """Keeps `module` and `dims` as given.

        :param module: An initialized `torch.nn.Module` the method builds upon,
            already on the device and dtype you want to run in.
        :param dims: The shape spec of the data the module was built for.
            ``state_dim`` sizes the latent; the covariate and coupling dims
            describe what the model expects on the conditioning side.
        """
        self._module = module
        self._dims = dims

    @property
    def module(self) -> torch.nn.Module:
        return self._module

    @property
    def dims(self) -> DataDimensions:
        return self._dims

    @property
    def device(self) -> torch.device:
        """Where a tensor this method allocates has to live; see :func:`_placement_of`."""
        return _placement_of(self.module)[0]

    @property
    def dtype(self) -> torch.dtype:
        """The dtype a tensor this method allocates has to have; see :func:`_placement_of`."""
        return _placement_of(self.module)[1]


class AbstractFlowMethod(AbstractMethod):
    """A method bound to the model's flow and neural field."""

    def __init__(self, module: torch.nn.Module, *, dims: DataDimensions, flow: Flow) -> None:
        super().__init__(module, dims=dims)
        if isinstance(flow.config.initial, SourceInitialConfig) and dims.source_state_dim is not None:
            raise ValueError("Source initialization needs the same state representation as the target.")
        self.flow = flow

    @property
    def requires_source(self) -> bool:
        return self.flow.requires_source or getattr(self.module, "requires_source", False)

    def field_conditions(self, inputs: FlowInputs) -> dict[str, torch.Tensor]:
        """Fields declaring ``requires_source=True`` receive the matched observation as ``source_state``."""
        if not getattr(self.module, "requires_source", False):
            return inputs.conditions
        if inputs.source is None:
            raise ValueError("This field requires source observations.")
        return {**inputs.conditions, "source_state": inputs.source}


# -------------------- Matching --------------------
class BaseMatcher(abc.ABC):
    """Base class for matching methods.

    Stores the `match_fn` callable used to match source and target populations.
    """

    def __init__(self, match_fn: MatchFn) -> None:
        """Initializes the matching method.

        :param match_fn: A callable satisfying `MatchFn`, used to match source
            and target populations from a batch of data.
        """
        self._match_fn = match_fn

    @abc.abstractmethod
    def match(self, step_data: StepData, *, generator: torch.Generator) -> tuple[StepData, dict[str, Any]]: ...

    @property
    def match_fn(self) -> MatchFn:
        return self._match_fn


class Matcher(BaseMatcher):
    """Public matching method.

    Returns ``step_data`` unchanged when no source coupling data is present
    or when ``match_fn`` yields no indices; otherwise returns a subscripted
    copy aligned on the matched indices.

    When ``match_fn`` takes ``return_matrix`` (the built-in couplings do), the metrics hold
    ``coupling_fallback``: 1 when the plan was degenerate and the batch was matched at random, as a
    device tensor, so checking it costs no host sync.
    """

    def __init__(self, match_fn: MatchFn) -> None:
        """Initializes the matcher.

        :param match_fn: Matches source and target populations from a batch. Without coupling reps it gets the
            source and target states, for a ``match_fn`` reading only row counts, like random pairing.
        """
        super().__init__(match_fn)
        self._returns_plan = "return_matrix" in inspect.signature(match_fn).parameters

    def match(self, step_data: StepData, *, generator: torch.Generator) -> tuple[StepData, dict[str, Any]]:
        """Matches the input state data using the underlying `match_fn`, drawing from ``generator``.

        Returns `step_data` unchanged when the batch has no sources, or when `match_fn` returns either
        `src_idxs` or `tgt_idxs` as `None`.
        """
        source_lin = step_data["source_coupling_lin"]
        source_quad = step_data["source_coupling_quad"]
        target_lin = step_data["target_coupling_lin"]
        target_quad = step_data["target_coupling_quad"]

        if source_lin is None and source_quad is None:
            if step_data["source_state"] is None:
                return step_data, {}
            # no coupling rep: a coupling that needs one is refused at build, so this one reads only the row counts
            source_lin, target_lin = step_data["source_state"], step_data["target_state"]

        kwargs = {"return_matrix": True} if self._returns_plan else {}
        src_idxs, tgt_idxs, *plan = self.match_fn(
            source_lin=source_lin,
            target_lin=target_lin,
            source_quad=source_quad,
            target_quad=target_quad,
            generator=generator,
            **kwargs,
        )

        if src_idxs is None or tgt_idxs is None:
            return step_data, {}
        metrics = {"coupling_fallback": degenerate_plan(plan[0]).float()} if plan else {}
        return subscript_step_data(step_data, src_idxs=src_idxs, tgt_idxs=tgt_idxs), metrics


# -------------------- Matched training --------------------
class MatchedTrainingMethod:
    """Runs a matcher over the batch, then delegates to the wrapped training method.

    Satisfies `SupportsTraining` structurally, so it is usable anywhere a plain
    training method is -- including wrapped again.
    """

    def __init__(self, method: SupportsTraining, matcher: BaseMatcher) -> None:
        """Initializes the matched training method.

        :param method: The training method to wrap around.
        :param matcher: The matcher pairing source and target, e.g.
            ``Matcher(match_fn)``. Taken rather than built, so a `BaseMatcher`
            subclass can be used in its place.
        """
        self._method = method
        self._matcher = matcher

    def compute_loss(self, step_data: StepData, *, generator: torch.Generator) -> tuple[torch.Tensor, dict[str, Any]]:
        matched, match_metrics = self._matcher.match(step_data, generator=generator)
        loss, metrics = self._method.compute_loss(matched, generator=generator)
        return loss, {**metrics, **match_metrics}

    @property
    def method(self) -> SupportsTraining:
        """The wrapped training method."""
        return self._method

    @property
    def matcher(self) -> BaseMatcher:
        """The matcher used to pair the data."""
        return self._matcher

    @property
    def module(self) -> torch.nn.Module:
        """The wrapped method's module; `SupportsTraining` requires it."""
        return self._method.module

    @property
    def dims(self) -> DataDimensions:
        """The wrapped method's shape spec; `SupportsTraining` requires it."""
        return self._method.dims

    @property
    def device(self) -> torch.device:
        """The wrapped method's placement; forwarded so any caller reaching for it sees the same one."""
        return self._method.device  # type: ignore[attr-defined]

    @property
    def dtype(self) -> torch.dtype:
        """The wrapped method's dtype; forwarded for the same reason as :attr:`~sckitflow.core.methods.MatchedTrainingMethod.device`."""
        return self._method.dtype  # type: ignore[attr-defined]
