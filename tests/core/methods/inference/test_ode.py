import math

import pytest
import torch
from pydantic import ValidationError
from tests.data.shared import data_dims

from sckitflow.core.methods import (
    FlowConfig,
    ODEInference,
    ODEInferenceConfig,
)
from sckitflow.core.probability_paths import AffinePathConfig, NoiseStartConfig, SourceStart, SourceStartConfig


class Field(torch.nn.Module):
    def __init__(self, has_source_encoder=False):
        super().__init__()
        self.has_source_encoder = has_source_encoder
        self.linear = torch.nn.Linear(1, 1)  # gives the method a device and dtype
        self.conditions = None
        self.source = None

    def get_vf_fn(self, *, condition_dict, source=None):
        self.conditions, self.source = condition_dict, source
        return lambda t, x: x


def ode(role="none", latent=None, sigma=None, **config):
    start = SourceStartConfig(sigma=sigma) if role == "start" else NoiseStartConfig()
    flow = FlowConfig(source_role=role, path=AffinePathConfig(start=start)).build()
    return ODEInference(
        Field(role == "condition"),
        ODEInferenceConfig(**config),
        dims=data_dims(),
        initial_distribution=flow.path.initial_distribution,
        latent=latent,
    )


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def batch(source=True):
    g = gen(1)
    return {
        "source_state": torch.randn(2, 4, generator=g) if source else None,
        "target_condition_data": {"cond": torch.randn(2, 3, generator=g)},
        "target_group_data": {"group": torch.randn(2, 2, generator=g)},
    }


def paired(source=None):
    return {
        "source_state": source,
        "target_condition_data": {"cond": torch.zeros(3, 4, 3)},
        "target_group_data": None,
        "n_obs": 4,
        "n_pairs": 3,
    }


def test_construction():
    method = ode()
    start = method.initial_distribution
    assert ODEInference(method.module, dims=method.dims, initial_distribution=start).config == ODEInferenceConfig()
    built = ODEInferenceConfig().build(method.module, dims=method.dims, initial_distribution=start)
    assert isinstance(built, ODEInference)
    method.module.double()
    assert method.dtype is torch.float64
    with pytest.raises(ValidationError):
        ODEInferenceConfig(n_steps=1)


@pytest.mark.parametrize(
    ("solver_kwargs", "n_steps", "growth"),
    [
        ({}, 2, 2.0),
        ({}, 5, 1.25**4),
        ({"method": "rk4"}, 2, 1 + 1 + 1 / 2 + 1 / 6 + 1 / 24),
        ({"method": "dopri5", "rtol": 1e-6, "atol": 1e-8}, 2, math.e),
    ],
)
def test_solver_integrates_the_field(solver_kwargs, n_steps, growth):
    method = ode(latent=torch.ones(2, 4), n_steps=n_steps, solver_kwargs=solver_kwargs, return_trajectory=True)
    pred = method.predict(batch(), generator=gen())
    torch.testing.assert_close(pred.X, torch.full((2, 4), growth), rtol=1e-4, atol=0)
    assert pred.traj.shape == (n_steps, 1, 2, 4)  # a single draw keeps its sample axis
    assert method.config.solver_kwargs == solver_kwargs


@pytest.mark.parametrize(("n_samples", "lead"), [(None, ()), (3, (3,))])
def test_conditions_follow_the_draw_axis(n_samples, lead):
    method = ode(n_samples=n_samples, n_steps=2)
    assert method.predict(batch(), generator=gen()).traj is None
    shapes = {k: v.shape for k, v in method.module.conditions.items()}
    assert shapes == {"cond": (*lead, 2, 3), "group": (*lead, 2, 2)}


def test_predict_depends_only_on_generator():
    method = ode(n_samples=3, n_steps=5)

    def predict(seed, global_seed):
        torch.manual_seed(global_seed)
        return method.predict(batch(), generator=gen(seed)).X

    torch.testing.assert_close(predict(0, 1), predict(0, 2))
    assert not torch.allclose(predict(0, 1), predict(1, 1))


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
def test_noise_draws(source, condition, rows, inputs, draws, override, shape):
    method = ode(n_steps=2, n_samples=draws, return_trajectory=True)
    method.module.double()
    step = {
        "source_state": torch.ones(5, 8) if source else None,
        "target_state": torch.ones(9, 17),  # inference must ignore target size and placement
        "target_group_data": {"group": torch.zeros(1, 2)} if condition else None,
        "target_condition_data": None,
    }
    if rows is not None:
        step["n_obs"] = rows
    pred = method.predict(step, generator=gen(), n_samples=override, n_obs=inputs)
    assert (pred.raw_samples is not None) == (len(shape) == 3)
    expected = torch.randn(shape, generator=gen(), dtype=torch.float64)
    torch.testing.assert_close(pred.traj[0], expected if len(shape) == 3 else expected.unsqueeze(0))


def test_transport_starts_at_the_source():
    step = batch()
    pred = ode("start", n_steps=2, return_trajectory=True).predict(step, generator=gen())
    assert pred.raw_samples is None
    torch.testing.assert_close(pred.traj[0, 0], step["source_state"])


@pytest.mark.parametrize(
    ("role", "source"),
    [("none", None), ("condition", torch.ones(3, 4, 4)), ("start", torch.randn(3, 4, 4))],
)
def test_paired_batches_keep_their_pair_axis(role, source):
    method = ode(role, n_steps=2, return_trajectory=True)
    pred = method.predict(paired(source), generator=gen())
    assert pred.raw_samples.shape == (3, 4, 4)
    assert method.module.conditions["cond"].shape == (3, 4, 3)
    assert method.module.source is (source if role == "condition" else None)
    if role == "start":
        torch.testing.assert_close(pred.traj[0], source)
    torch.testing.assert_close(method.predict(paired(source), generator=gen(), n_samples=1).X, pred.X)


@pytest.mark.parametrize(
    ("role", "config", "step", "n_samples", "match"),
    [
        ("none", {}, batch(source=False), None, "needs n_obs"),
        ("none", {}, batch(), 0, "positive"),
        ("start", {"latent": torch.ones(2, 4)}, batch(), 0, "positive"),
        ("none", {}, paired(), 2, "sample axis"),
        ("start", {}, batch(), 2, "one draw per input"),
        ("start", {"n_samples": 3}, batch(), None, "one draw per input"),
        ("condition", {}, batch(source=False), None, "conditions on source observations"),
        ("start", {"latent": torch.ones(2, 4)}, batch(), None, "replaces the source start"),
    ],
)
def test_invalid_draws_raise(role, config, step, n_samples, match):
    with pytest.raises(ValueError, match=match):
        ode(role, **config).predict(step, generator=gen(), n_samples=n_samples)


def test_fixed_latent_replaces_only_the_initial_draw():
    method = ode("start", latent=torch.ones(2, 4), n_steps=2, n_samples=3)
    assert method.predict(batch(source=False), generator=gen()).X.shape == (2, 4)
    with pytest.raises(ValueError, match="fixed latent"):
        method.predict(batch(source=False), generator=gen(), n_samples=2)
    with pytest.raises(ValueError, match="conditions on source observations"):
        ode("condition", latent=torch.ones(2, 4), n_steps=2).predict(batch(source=False), generator=gen())


def test_n_obs_must_match_the_source():
    with pytest.raises(ValueError, match="does not match"):
        ode(n_steps=2).predict(batch(), generator=gen(), n_obs=7)
    with pytest.raises(ValueError, match="does not match"):
        ode(n_steps=2).predict(paired(), generator=gen(), n_obs=99)


def test_exact_source_start_rejects_a_source_encoder():
    with pytest.raises(ValueError, match="source_encoder on the field needs"):
        ODEInference(Field(True), dims=data_dims(), initial_distribution=SourceStart())


def test_noisy_source_start_draws_per_cell():
    method = ode("start", sigma=0.5, n_steps=2)
    pred = method.predict(batch(), generator=gen(), n_samples=3)
    assert pred.raw_samples.shape[0] == 3
