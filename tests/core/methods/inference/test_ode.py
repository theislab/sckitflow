import math

import pytest
import torch
from pydantic import ValidationError
from tests.data.shared import data_dims

from sckitflow.core.methods import ODEInference, ODEInferenceConfig
from sckitflow.core.probability_paths import (
    AffinePathConfig,
    ConstantNoiseConfig,
    NoiseStartConfig,
    SourceStartConfig,
)


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)  # gives the method a device and dtype
        self.conditions = None
        self.source = None

    def get_vf_fn(self, *, condition_dict, source=None):
        self.conditions, self.source = condition_dict, source
        return lambda t, x: x


def ode(start="noise", latent=None, sigma=None, noise=None, **config):
    start = SourceStartConfig(sigma=sigma) if start == "source" else NoiseStartConfig()
    path = AffinePathConfig(start=start, noise=noise)
    return ODEInference(Field(), ODEInferenceConfig(probability_path=path, **config), dims=data_dims(), latent=latent)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def batch(source=True):
    g = gen(1)
    return {
        "source_state": torch.randn(2, 4, generator=g) if source else None,
        "target_condition_data": {"cond": torch.randn(2, 3, generator=g)},
        "target_group_data": {"group": torch.randn(2, 2, generator=g)},
    }


def test_construction():
    method = ode()
    built = method.config.build(method.module, dims=method.dims)
    assert isinstance(built, ODEInference)
    method.module.double()
    assert method.dtype is torch.float64
    with pytest.raises(ValidationError):
        ODEInferenceConfig(probability_path=method.config.probability_path, n_steps=1)
    with pytest.raises(ValidationError, match="probability_path"):
        ODEInferenceConfig()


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
    assert pred.traj.shape[0] == n_steps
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


def test_source_start_is_the_latent():
    step = batch()
    pred = ode("source", n_steps=2, return_trajectory=True).predict(step, generator=gen())
    assert pred.raw_samples is None
    torch.testing.assert_close(pred.traj[0, 0], step["source_state"])


@pytest.mark.parametrize(
    "kwargs", [{"sigma": 0.5}, {"noise": ConstantNoiseConfig(sigma=0.5)}], ids=["noisy start", "constant noise"]
)
def test_noisy_starts_draw_per_cell(kwargs):
    pred = ode("source", n_steps=2, **kwargs).predict(batch(), generator=gen(), n_samples=3)
    assert pred.raw_samples.shape[:2] == (3, 2)


@pytest.mark.parametrize(
    ("start", "step", "n_samples", "match"),
    [
        ("noise", batch(source=False), None, "needs n_obs"),
        ("noise", batch(), 0, "positive"),
        ("source", {**batch(source=False), "n_obs": 2}, None, "requires source observations"),
    ],
)
def test_invalid_draws_raise(start, step, n_samples, match):
    with pytest.raises(ValueError, match=match):
        ode(start).predict(step, generator=gen(), n_samples=n_samples)
