from unittest.mock import patch

import pandas as pd
import pytest
import torch
from modelbinder.registry import component
from pydantic import ValidationError

from sckitflow._samplers import (
    NoiseSamplerConfig,
)
from sckitflow.core._types import PredictionData
from sckitflow.core.methods import FlowConfig, IsotropicGaussianNoiseSamplerConfig, SourceInitialConfig
from sckitflow.core.methods.inference._ode import ODEInference, ODEInferenceConfig
from sckitflow.core.surrogate._potential import _pair_leaf
from sckitflow.data._dims import DataDimensions

NOISE = FlowConfig(initial=IsotropicGaussianNoiseSamplerConfig()).build()
TRANSPORT = FlowConfig(initial=SourceInitialConfig()).build()
MODULE = "sckitflow.core.methods.inference._ode"


class DummyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, t, x, **kwargs):
        return self.linear(x)

    def get_vf_fn(self, *args, **kwargs):
        return self.forward


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.fixture
def dims() -> DataDimensions:
    return DataDimensions(
        state_dim=4,
        feature_names=pd.Index([f"f{i}" for i in range(4)]),
        condition_reps_dims={"cond": 3, "group": 2},
        condition_continuous_dims=None,
        response_reps_dims=None,
        response_continuous_dims=None,
        source_lin_dim=None,
        source_quad_dim=None,
        target_lin_dim=None,
        target_quad_dim=None,
    )


@pytest.fixture
def dummy_module():
    return DummyModule()


@pytest.fixture
def step_data():
    """A batch with no `target_state`: `predict` no longer reads it."""
    g = gen(1)
    return {
        "source_state": torch.randn(2, 4, generator=g),
        "target_condition_data": {"cond": torch.randn(2, 3, generator=g)},
        "target_group_data": {"group": torch.randn(2, 2, generator=g)},
    }


@pytest.fixture
def make_inference(dummy_module, dims):
    """Build an ``ODEInference`` from config fields."""

    def _make(latent=None, flow=NOISE, **config):
        return ODEInference(dummy_module, ODEInferenceConfig(**config), dims=dims, flow=flow, latent=latent)

    return _make


@pytest.fixture
def mocks():
    with (
        patch(f"{MODULE}.Flow.sample") as prep,
        patch(f"{MODULE}.ODESolver") as solver_cls,
        patch(f"{MODULE}.aggregate_predictions") as agg,
        patch(f"{MODULE}.expand_conditioning") as expand,
    ):
        expand.return_value = {}
        solver_cls.return_value.solve.return_value = torch.zeros(2, 4)
        agg.return_value = (torch.zeros(2, 4), None, None)
        yield {"prep": prep, "solver_cls": solver_cls, "agg": agg, "expand": expand}


def test_init_stores_module_config_and_dims(make_inference, dummy_module, dims):
    inference = make_inference(solver_kwargs={"rtol": 1e-5}, return_trajectory=True, n_steps=42, n_samples=7)

    assert inference.module is dummy_module
    assert inference.dims is dims
    assert inference.flow is NOISE
    assert inference.latent is None
    assert inference.config.solver_kwargs == {"rtol": 1e-5}
    assert inference.config.return_trajectory is True
    assert inference.config.n_steps == 42
    assert inference.config.n_samples == 7


def test_default_config(dummy_module, dims):
    inference = ODEInference(dummy_module, dims=dims, flow=NOISE)
    assert inference.config == ODEInferenceConfig()
    assert ODEInferenceConfig().build(dummy_module, dims=dims, flow=NOISE).module is dummy_module


def test_build_via_config_threads_dims(dummy_module, dims):
    inference = ODEInferenceConfig(n_steps=4).build(dummy_module, dims=dims, flow=NOISE)
    assert inference.dims is dims
    assert isinstance(inference, ODEInference)


def test_placement_tracks_the_module(dummy_module, dims):
    """`device` / `dtype` are read live; a module moved after construction is picked up."""
    inference = ODEInference(dummy_module, ODEInferenceConfig(n_steps=4), dims=dims, flow=NOISE)
    assert inference.dtype is torch.float32
    dummy_module.double()
    assert inference.dtype is torch.float64


# -------------------- Validation --------------------
def test_n_steps_must_be_at_least_two():
    with pytest.raises(ValidationError):
        ODEInferenceConfig(n_steps=1)


def test_predict_uses_user_supplied_latent(make_inference, step_data, mocks):
    make_inference(latent=torch.randn(5, 4, generator=gen()), n_samples=3).predict(step_data, generator=gen())

    mocks["prep"].assert_not_called()
    assert mocks["solver_cls"].return_value.solve.call_args.args[0].shape == (5, 4)


def test_predict_prepares_latent_with_dims_and_placement(make_inference, step_data, mocks, dims, dummy_module):
    inference = make_inference(n_samples=4)
    g = gen()
    mocks["prep"].return_value = torch.zeros(4, 2, dims.state_dim)
    inference.predict(step_data, generator=g)

    mocks["prep"].assert_called_once()
    args, kwargs = mocks["prep"].call_args
    assert args[0].source is step_data["source_state"]
    assert set(args[0].conditions) == {"cond", "group"}
    assert args[1] == (4, 2, dims.state_dim)
    # Keyword: placement, samples, noise, generator.
    first_param = next(dummy_module.parameters())
    assert kwargs["device"] == first_param.device
    assert kwargs["dtype"] == first_param.dtype
    assert kwargs["generator"] is g


def test_predict_does_not_read_target_state(make_inference, mocks):
    """The refactor's headline: a batch without `target_state` still predicts."""
    inference = make_inference(latent=torch.zeros(2, 4))
    batch_without_target = {
        "source_state": torch.zeros(2, 4),
        "target_condition_data": {"cond": torch.zeros(2, 3)},
        "target_group_data": {"group": torch.zeros(2, 2)},
    }
    inference.predict(batch_without_target, generator=gen())  # no KeyError


def test_solver_uses_default_method_when_not_specified(make_inference, step_data, mocks):
    make_inference(latent=torch.zeros(2, 4)).predict(step_data, generator=gen())
    assert mocks["solver_cls"].call_args.kwargs["method"] == "euler"


def test_solver_uses_supplied_method(make_inference, step_data, mocks):
    make_inference(latent=torch.zeros(2, 4), solver_kwargs={"method": "rk4", "rtol": 1e-6}).predict(
        step_data, generator=gen()
    )
    solve_kwargs = mocks["solver_cls"].return_value.solve.call_args.kwargs["solver_kwargs"]
    assert mocks["solver_cls"].call_args.kwargs["method"] == "rk4"
    assert solve_kwargs == {"rtol": 1e-6}


def test_predict_does_not_mutate_config_solver_kwargs(make_inference, step_data, mocks):
    inference = make_inference(latent=torch.zeros(2, 4), solver_kwargs={"method": "rk4", "rtol": 1e-6})
    inference.predict(step_data, generator=gen())
    inference.predict(step_data, generator=gen())
    assert inference.config.solver_kwargs == {"method": "rk4", "rtol": 1e-6}
    assert mocks["solver_cls"].call_args.kwargs["method"] == "rk4"


def test_time_grid_uses_n_steps_and_latent_properties(make_inference, step_data, mocks):
    """The grid is built from the latent's own dtype/device, not from any batch tensor.

    A user-supplied latent is placed at the module's dtype before the grid is
    built, so the test's latent has to match the module (float32 here) for the
    assertion to be about the grid rather than about the placement rule.
    """
    latent = torch.zeros(2, 4)  # float32, same as the dummy module
    with patch(f"{MODULE}.torch.linspace", wraps=torch.linspace) as mock_linspace:
        make_inference(latent=latent, n_steps=7).predict(step_data, generator=gen())

    kwargs = mock_linspace.call_args.kwargs
    assert kwargs["steps"] == 7
    assert kwargs["device"] == latent.device
    assert kwargs["dtype"] == latent.dtype


def test_return_trajectory_is_forwarded_to_solve_and_aggregate(make_inference, step_data, mocks):
    make_inference(latent=torch.zeros(2, 4), return_trajectory=True).predict(step_data, generator=gen())
    assert mocks["solver_cls"].return_value.solve.call_args.kwargs["return_trajectory"] is True
    assert mocks["agg"].call_args.kwargs["return_trajectory"] is True


def test_predict_returns_prediction_data_with_expected_fields(make_inference, step_data, mocks):
    X, traj, raw = torch.zeros(2, 4), torch.ones(10, 2, 4), torch.full((2, 4), 2.0)
    mocks["agg"].return_value = (X, traj, raw)
    result = make_inference(latent=torch.zeros(2, 4)).predict(step_data, generator=gen())

    assert isinstance(result, PredictionData)
    assert result.X is X
    assert result.traj is traj
    assert result.raw_samples is raw


def test_predict_passes_condition_dict_to_solver(make_inference, step_data, mocks):
    cond = {"cond": torch.zeros(2, 3)}
    mocks["expand"].return_value = cond
    make_inference(latent=torch.zeros(2, 4)).predict(step_data, generator=gen())

    expand_cond = mocks["expand"].call_args.args[1]
    assert set(expand_cond) == {"cond", "group"}
    solver_kwargs = mocks["solver_cls"].call_args.kwargs
    assert solver_kwargs["condition_dict"] is cond


def test_predict_depends_only_on_generator(make_inference, step_data):
    inference = make_inference(n_samples=3, n_steps=5)

    def predict(seed, global_seed):
        torch.manual_seed(global_seed)
        return inference.predict(step_data, generator=gen(seed)).X

    torch.testing.assert_close(predict(0, 1), predict(0, 2))
    assert not torch.allclose(predict(0, 1), predict(1, 1))


def test_solver_kwargs_may_set_the_tolerances(make_inference, step_data, dims):
    inference = make_inference(n_steps=5, solver_kwargs={"method": "dopri5", "rtol": 1e-4, "atol": 1e-5})
    out = inference.predict(step_data, generator=gen(0))
    assert out.X.shape == (step_data["source_state"].shape[0], dims.state_dim)


# -------------------- Standalone generation --------------------
@pytest.mark.parametrize(
    ("source", "condition", "rows", "inputs", "draws", "override", "shape"),
    [
        (True, True, None, None, 3, None, (3, 5, 4)),
        (False, True, 5, None, 3, None, (3, 5, 4)),
        (False, True, 5, None, None, None, (5, 4)),
        (False, False, None, None, 7, None, (7, 4)),
        (False, False, None, None, None, None, (1, 4)),
        (False, False, 8, None, None, 3, (3, 4)),
        (False, False, None, 5, None, 3, (3, 5, 4)),
    ],
)
def test_inference_draws(dummy_module, dims, source, condition, rows, inputs, draws, override, shape):
    method = ODEInference(
        dummy_module.double(),
        ODEInferenceConfig(n_steps=2, n_samples=draws, return_trajectory=True),
        dims=dims,
        flow=NOISE,
    )
    batch = {
        "source_state": torch.ones(5, 8) if source else None,
        "target_state": torch.ones(9, 17),  # inference must ignore target size and placement
        "target_group_data": {"group": torch.zeros(1, 2)} if condition else None,
        "target_condition_data": None,
    }
    if rows is not None:
        batch["n_obs"] = rows
    pred = method.predict(batch, generator=gen(), n_samples=override, n_obs=inputs)
    assert (pred.raw_samples is not None) == (len(shape) == 3)
    expected = torch.randn(shape, generator=gen(), dtype=torch.float64)
    torch.testing.assert_close(pred.traj[0], expected if len(shape) == 3 else expected.unsqueeze(0))


def test_conditioned_draws_need_observation_count(make_inference, step_data):
    with pytest.raises(ValueError, match="n_obs"):
        make_inference().predict({**step_data, "source_state": None}, generator=gen())


def test_transport_uses_source(make_inference, step_data):
    pred = make_inference(flow=TRANSPORT, n_steps=2, return_trajectory=True).predict(step_data, generator=gen())
    assert pred.raw_samples is None
    torch.testing.assert_close(pred.traj[0, 0], step_data["source_state"])


def _zeros(shape, *, generator, device=None, dtype=None):
    return torch.zeros(shape, device=device, dtype=dtype)


@component("noise_sampler.test_zeros")
class _ZerosNoiseConfig(NoiseSamplerConfig):
    fn = _zeros


def test_custom_noise_sampler_reaches_the_method(make_inference):
    assert make_inference(flow=FlowConfig(initial=_ZerosNoiseConfig()).build()).flow.initial is _zeros


def test_surrogate_source_pairs(make_inference, monkeypatch):
    source = torch.randn(3, 4)
    batch, _ = _pair_leaf({"source_state": source}, {"cond": torch.randn(4, 3)})
    method = make_inference(n_steps=2, flow=TRANSPORT)
    method.module.requires_source = True

    def bind(*, condition_dict):
        assert condition_dict["cond"].shape == (3, 4, 3)
        assert condition_dict["source_state"].shape == (3, 4, 4)
        return lambda t, x: torch.zeros_like(x)

    monkeypatch.setattr(method.module, "get_vf_fn", bind)
    pred = method.predict(batch, generator=gen())
    torch.testing.assert_close(pred.raw_samples, source[:, None, :].expand(3, 4, 4))


def test_paired_noise_accepts_one_draw(make_inference):
    batch, _ = _pair_leaf({"source_state": torch.ones(3, 4)}, {"cond": torch.zeros(4, 3)})
    method = make_inference(n_steps=2)
    single = method.predict(batch, generator=gen(), n_samples=1)
    implicit = method.predict(batch, generator=gen())
    torch.testing.assert_close(single.raw_samples, implicit.raw_samples)
    with pytest.raises(ValueError, match="sample axis"):
        method.predict(batch, generator=gen(), n_samples=2)


def test_fixed_latent_bypasses_only_initial_source(make_inference, step_data):
    method = make_inference(flow=TRANSPORT, latent=torch.ones(2, 4), n_steps=2)
    batch = {**step_data, "source_state": None}
    assert method.predict(batch, generator=gen()).X.shape == (2, 4)
    method.module.requires_source = True
    with pytest.raises(ValueError, match="field requires source"):
        method.predict(batch, generator=gen())
