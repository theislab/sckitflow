from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from modelbinder.registry import component
from pydantic import Field, PositiveInt

from sckitflow.core._data_utils import (
    expand_conditioning,
)
from sckitflow.core._types import PredictionData, StepData, VfFn
from sckitflow.core.methods._base import AbstractFlowMethod, InferenceMethodConfig
from sckitflow.core.methods._flow import FlowInputs
from sckitflow.core.methods.inference._utils import aggregate_predictions
from sckitflow.core.probability_paths._starts import Start
from sckitflow.core.solvers import ODESolver
from sckitflow.data._dims import DataDimensions

__all__ = ["ODEInference", "ODEInferenceConfig"]


class ODEInference(AbstractFlowMethod):
    """ODE inference from an underlying velocity-field module.

    The module is expected to implement ``.get_vf_fn`` to compile a
    ``vf_fn(t, xt)`` function compatible with ``torchdiffeq``.

    Constructed from the module, the training path at :math:`t = 0`, and the data shape spec:

    .. code-block:: python

        flow = FlowConfig(source_role="none", path=AffinePathConfig(start=NoiseStartConfig())).build()
        inference = ODEInference(
            module,
            ODEInferenceConfig(n_steps=50),
            initial_distribution=flow.path.initial_distribution,
            dims=dm.get_data_dimensionalities(adata),
        )
    """

    def __init__(
        self,
        module: torch.nn.Module,
        config: ODEInferenceConfig | None = None,
        *,
        dims: DataDimensions,
        initial_distribution: Start,
        latent: torch.Tensor | None = None,
    ) -> None:
        """Initializes the ODE inference method.

        :param module: An initialized neural module the method builds upon.
        :param config: Solver settings and draw count.
        :param initial_distribution: Where the ODE starts, ``path.initial_distribution`` of the path the module was trained on.
        :param dims: The shape spec of the data the module was built for. Its
            ``state_dim`` sizes the latent.
        :param latent: Optional initial latent state; when provided, sampling from
            the initial distribution is skipped. It is moved to the module's device
            and dtype. Live, so not part of the config.
        """
        super().__init__(module, dims=dims, initial_distribution=initial_distribution)
        self.config = ODEInferenceConfig() if config is None else config
        self._latent = latent
        # Reject a configured draw count the flow cannot honor here, not on the first batch.
        self.resolve_draws(None)

    def resolve_draws(self, n_samples: int | None) -> int | None:
        """Resolve draw counts before batching. A deterministic start has no draw axis unless a latent replaces it."""
        if n_samples is not None and n_samples < 1:
            raise ValueError("n_samples must be positive.")
        if self.latent is not None and n_samples not in (None, 1):
            raise ValueError("A fixed latent already holds every draw. Omit n_samples.")
        draws = self.config.n_samples if n_samples is None else n_samples
        if not self.initial_distribution.deterministic or self.latent is not None:
            return draws
        if draws not in (None, 1):
            raise ValueError("A deterministic flow supports one draw per input.")
        return None

    def predict(
        self,
        step_data: StepData,
        *,
        generator: torch.Generator,
        n_samples: int | None = None,
        n_obs: int | None = None,
        velocity_transform: Callable[[VfFn], VfFn] | None = None,
    ) -> PredictionData:
        """Integrates the ODE and returns the aggregated prediction.

        A per-call ``n_samples`` overrides the configured draw count without changing it.
        ``n_obs`` gives the latent a batch axis of that many rows, e.g. one per input cell of a noise prior;
        it defaults to ``step_data["n_obs"]`` when there are conditions.
        ``velocity_transform`` wraps the field after binding the conditions.

        The latent is drawn at ``dims.state_dim`` on the module's own device and
        dtype. Batch shape is the source's rows when present, else ``step_data["n_obs"]``; an unconditional
        batch without a source draws ``n_samples`` standalone samples. A caller-supplied ``latent`` overrides both.
        """
        inputs = FlowInputs.from_batch(step_data)
        source_state = inputs.source
        condition_dict = inputs.conditions
        field_source = self.field_source(inputs)

        # Initial states can come from an observed source or a distribution.
        draws = self.resolve_draws(n_samples)
        # Surrogate prediction already lays out pairs along the sample axis (pairs, settings, features).
        n_pairs = step_data.get("n_pairs")
        if self.latent is not None:
            if self.initial_distribution.from_source and source_state is not None:
                raise ValueError("A fixed latent replaces the source start. Pass the latent or the sources, not both.")
            latent = self.latent.to(device=self.device, dtype=self.dtype)
        else:
            if n_pairs is not None:
                if draws not in (None, 1):
                    raise ValueError("Paired batches already include a sample axis.")
                if n_obs not in (None, step_data["n_obs"]):
                    raise ValueError(f"n_obs={n_obs} does not match the {step_data['n_obs']} paired rows.")
                shape = (n_pairs, step_data["n_obs"], self.dims.state_dim)
            else:
                if source_state is not None:
                    rows = source_state.shape[0]
                    if n_obs not in (None, rows):
                        raise ValueError(f"n_obs={n_obs} does not match the {rows} source rows.")
                else:
                    # An unconditional prior has no inputs to replicate unless the caller gives it rows,
                    # e.g. one draw per input cell with guidance. Conditions default to the batch's rows.
                    rows = n_obs if n_obs is not None or not condition_dict else step_data.get("n_obs")
                if rows is None and condition_dict:
                    raise ValueError("Conditional generation without sources needs n_obs.")
                if rows is None:
                    shape = (1 if draws is None else draws, self.dims.state_dim)
                else:
                    shape = (rows, self.dims.state_dim) if draws is None else (draws, rows, self.dims.state_dim)
            latent = self.initial_distribution.sample(
                source_state, shape, generator=generator, device=self.device, dtype=self.dtype
            )

        if n_pairs is None:
            condition_dict = expand_conditioning(latent, condition_dict)
            if field_source is not None and latent.dim() == 3:
                field_source = field_source.unsqueeze(0).expand(latent.shape[0], *field_source.shape)

        solver_kwargs = dict(self.config.solver_kwargs)
        solver_kwargs.setdefault("method", "euler")
        method = solver_kwargs.pop("method")

        time_grid = torch.linspace(0.0, 1.0, steps=self.config.n_steps, device=latent.device, dtype=latent.dtype)
        solver = ODESolver(
            self.module,
            method=method,
            condition_dict=condition_dict,
            source=field_source,
            device_id=str(latent.device),
        )

        predictions = solver.solve(
            latent,
            time_grid,
            solver_kwargs=solver_kwargs,
            return_trajectory=self.config.return_trajectory,
            velocity_transform=velocity_transform,
        )

        X, traj, raw_samples = aggregate_predictions(
            predictions=predictions,
            latent_shape=latent.shape,
            return_trajectory=self.config.return_trajectory,
        )
        return PredictionData(X=X, traj=traj, raw_samples=raw_samples)

    @property
    def latent(self) -> torch.Tensor | None:
        return self._latent


@component("sckitflow.inference_method.ode")
class ODEInferenceConfig(InferenceMethodConfig):
    """Solver settings and draw count for ODE prediction."""

    solver_kwargs: dict[str, Any] = {}
    """Forwarded to the ODE solver. ``method`` defaults to ``"euler"``."""
    return_trajectory: bool = False
    """Return the whole trajectory instead of only the endpoint."""
    n_steps: int = Field(default=100, ge=2)
    """Points on the solver's time grid, both ends included."""
    n_samples: PositiveInt | None = None
    """Draws per batch element. Multiple draws are retained in raw_samples and averaged in X."""

    def build(self, module: torch.nn.Module, *, dims: DataDimensions, initial_distribution: Start) -> ODEInference:
        return ODEInference(module, self, dims=dims, initial_distribution=initial_distribution)
