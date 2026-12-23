from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from modelbinder.registry import component
from pydantic import Field, PositiveInt

from sckitflow.core._data_utils import (
    expand_conditioning,
    get_tensor_dict_from_data,
)
from sckitflow.core._types import PredictionData, StepData, VfFn
from sckitflow.core.methods._base import AbstractFlowMethod, FlowMethodConfig, InferenceMethodConfig
from sckitflow.core.methods.inference._utils import aggregate_predictions
from sckitflow.core.solvers import ODESolver
from sckitflow.data._dims import DataDimensions

__all__ = ["ODEInference", "ODEInferenceConfig"]


class ODEInference(AbstractFlowMethod):
    """ODE inference from an underlying velocity-field module.

    The module is expected to implement ``.get_vf_fn`` to compile a
    ``vf_fn(t, xt)`` function compatible with ``torchdiffeq``.

    Constructed from the module, the flow configuration, and the data shape spec:

    .. code-block:: python

        inference = ODEInference(
            module,
            ODEInferenceConfig(n_steps=50),
            dims=dm.get_data_dimensionalities(adata),
        )
    """

    def __init__(
        self,
        module: torch.nn.Module,
        config: ODEInferenceConfig | None = None,
        *,
        dims: DataDimensions,
        latent: torch.Tensor | None = None,
    ) -> None:
        """Initializes the ODE inference method.

        :param module: An initialized neural module the method builds upon.
        :param config: The flow and solver settings; ``None`` takes every default.
        :param dims: The shape spec of the data the module was built for. Its
            ``state_dim`` sizes the latent.
        :param latent: Optional initial latent state; when provided, sampling from
            the noise distribution is skipped. It is moved to the module's device
            and dtype. Live, so not part of the config.
        """
        self.config = ODEInferenceConfig() if config is None else config
        super().__init__(module, self.config, dims=dims)
        self._latent = latent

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
        ``velocity_transform`` wraps the field after binding the source and conditions.

        The latent is drawn at ``dims.state_dim`` on the module's own device and
        dtype. Batch shape is the source's rows when present, else ``step_data["n_obs"]``; an unconditional
        batch without a source draws ``n_samples`` standalone samples. A caller-supplied ``latent`` overrides both.
        """
        source_state = step_data["source_state"]

        condition_dict = {
            **get_tensor_dict_from_data(step_data["target_condition_data"]),
            **get_tensor_dict_from_data(step_data.get("source_condition_data")),
            **get_tensor_dict_from_data(step_data["target_group_data"]),
        }

        if n_samples is not None and n_samples < 1:
            raise ValueError("n_samples must be positive.")
        if self.latent is None:
            start = self.probability_path.initial_distribution
            draws = self.config.n_samples if n_samples is None else n_samples
            if source_state is not None:
                rows = source_state.shape[0]
            else:
                rows = n_obs if n_obs is not None or not condition_dict else step_data.get("n_obs")
            if rows is None and condition_dict:
                raise ValueError("Cannot size the latent: conditional generation without a source needs n_obs.")
            if source_state is not None and start.deterministic:
                shape = tuple(source_state.shape)  # the source is the latent
            elif rows is None:
                shape = (1 if draws is None else draws, self.dims.state_dim)
            else:
                shape = (rows, self.dims.state_dim) if draws is None else (draws, rows, self.dims.state_dim)
            latent = start.sample(source_state, shape, generator=generator, device=self.device, dtype=self.dtype)
        else:
            # The only tensor the method does not draw itself; placed on the
            # module's device and dtype, matching what the sampler above produces.
            latent = self.latent.to(device=self.device, dtype=self.dtype)

        condition_dict, source_expanded = expand_conditioning(
            latent,
            condition_dict,
            source_state,
        )

        solver_kwargs = dict(self.config.solver_kwargs)
        solver_kwargs.setdefault("method", "euler")
        method = solver_kwargs.pop("method")

        time_grid = torch.linspace(0.0, 1.0, steps=self.config.n_steps, device=latent.device, dtype=latent.dtype)
        solver = ODESolver(
            self.module,
            method=method,
            condition_dict=condition_dict,
            source=source_expanded,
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
class ODEInferenceConfig(FlowMethodConfig, InferenceMethodConfig):
    """ODE inference over a trained velocity field: the flow settings plus the solver's."""

    solver_kwargs: dict[str, Any] = {}
    """Forwarded to the ODE solver. ``method`` defaults to ``"euler"``."""
    return_trajectory: bool = False
    """Return the whole trajectory instead of only the endpoint."""
    n_steps: int = Field(default=100, ge=2)
    """Points on the solver's time grid, both ends included."""
    n_samples: PositiveInt | None = None
    """Samples per batch element. A start that is the source cell itself has one. With several, the prediction's
    ``X`` is their mean (a conditional mean, not a sample); every sample stays in ``obsm["raw_samples"]``."""

    def build(self, module: torch.nn.Module, *, dims: DataDimensions) -> ODEInference:
        return ODEInference(module, self, dims=dims)
