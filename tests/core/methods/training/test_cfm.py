import pytest
import torch
from tests.data.shared import data_dims

from sckitflow.core.methods import CFMTraining, CFMTrainingConfig
from sckitflow.core.probability_paths import (
    AffinePathConfig,
    BridgeNoiseConfig,
    LinearInterpolantConfig,
    NoiseStartConfig,
    SourceStartConfig,
    TrigInterpolantConfig,
)


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)  # gives the method a device and dtype
        self.call = None

    def forward(self, t, x, condition_dict=None, source=None):
        self.call = t, x, condition_dict, source
        return torch.zeros_like(x)


def config(start="source", **path):
    start = SourceStartConfig() if start == "source" else NoiseStartConfig()
    return CFMTrainingConfig(probability_path=AffinePathConfig(start=start, **path))


def cfm(start="source", **path):
    return CFMTraining(Field(), config(start, **path), dims=data_dims())


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def batch(source=True, dtype=torch.float32):
    g = gen(1)
    x0, x1 = torch.randn(2, 2, 4, generator=g, dtype=dtype)
    return {
        "source_state": x0 if source else None,
        "target_state": x1,
        "target_condition_data": {"c": torch.randn(2, 3, generator=g, dtype=dtype)},
        "target_group_data": {"g": torch.randn(1, 2, generator=g, dtype=dtype)},
    }


def test_construction():
    method = cfm()
    built = method.config.build(method.module, dims=method.dims)
    assert isinstance(built, CFMTraining) and built.module is method.module
    method.module.double()
    assert method.dtype is torch.float64


@pytest.mark.parametrize(
    ("start", "source", "dtype"),
    [
        ("source", True, torch.float32),
        ("source", True, torch.float64),
        ("noise", False, torch.float32),
        ("noise", True, torch.float32),
    ],
    ids=["source", "source-float64", "noise", "noise-with-source"],
)
def test_loss_regresses_the_linear_velocity(start, source, dtype):
    method = cfm(start)
    step = batch(source=source, dtype=dtype)
    loss, logs = method.compute_loss(step, generator=gen())

    # Replay the draws: initial noise (if any), then times.
    g = gen()
    x0 = step["source_state"] if start == "source" else torch.randn(2, 4, generator=g)
    t = torch.rand(2, generator=g, dtype=x0.dtype)[:, None]
    x1 = step["target_state"]
    seen_t, seen_x, conditions, seen_source = method.module.call
    torch.testing.assert_close(seen_t[:, None], t)
    torch.testing.assert_close(seen_x, (1 - t) * x0 + t * x1)
    torch.testing.assert_close(loss, ((x1 - x0) ** 2).mean())
    assert loss.dtype == dtype and not logs["loss"].requires_grad and logs["loss"] == loss
    expected = {**step["target_condition_data"], **step["target_group_data"]}
    assert conditions.keys() == expected.keys() and all(conditions[k] is v for k, v in expected.items())
    assert seen_source is step["source_state"]


@pytest.mark.parametrize("start", ["source", "noise"])
def test_loss_depends_only_on_generator(start):
    method = cfm(start, noise=BridgeNoiseConfig(sigma=0.1))

    def loss(seed, global_seed):
        torch.manual_seed(global_seed)
        return method.compute_loss(batch(), generator=gen(seed))[0]

    torch.testing.assert_close(loss(0, 1), loss(0, 2))
    assert not torch.allclose(loss(0, 1), loss(1, 1))


def test_noise_start_ignores_a_source_of_another_width():
    method = cfm("noise")
    step = {**batch(), "source_state": torch.randn(2, 999)}
    method.compute_loss(step, generator=gen())
    g = gen()
    x0 = torch.randn(2, 4, generator=g)
    t = torch.rand(2, generator=g)[:, None]
    torch.testing.assert_close(method.module.call[1], (1 - t) * x0 + t * step["target_state"])


@pytest.mark.parametrize("interpolant_cls", [LinearInterpolantConfig, TrigInterpolantConfig])
def test_bridge_gradients_stay_finite(interpolant_cls):
    method = cfm(interpolant=interpolant_cls(), noise=BridgeNoiseConfig(sigma=0.5))
    x = torch.zeros(8192, 4, requires_grad=True)
    step = {"source_state": x, "target_state": x, "target_condition_data": None, "target_group_data": None}
    loss, _ = method.compute_loss(step, generator=gen(42))
    t = method.module.call[0]
    torch.testing.assert_close(t, torch.rand(t.shape, generator=gen(42)), atol=0, rtol=0)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
