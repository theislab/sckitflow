import pytest
import torch
from tests.data.shared import data_dims

from sckitflow.core.methods import (
    CFMTraining,
    CFMTrainingConfig,
    FlowConfig,
    FlowInputs,
    IsotropicGaussianNoiseSamplerConfig,
    SourceInitialConfig,
)
from sckitflow.core.probability_paths import LinearPathConfig, TrigPathConfig


class Field(torch.nn.Module):
    """Predicts zero velocity and records its inputs."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)  # gives the method a device and dtype
        self.call = None

    def forward(self, t, x, condition_dict=None):
        self.call = t, x, condition_dict
        return torch.zeros_like(x)


def cfm(initial=None, path=None):
    flow = FlowConfig(initial=initial or SourceInitialConfig(), path=path or LinearPathConfig()).build()
    return CFMTraining(Field(), CFMTrainingConfig(), dims=data_dims(), flow=flow)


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
    built = CFMTrainingConfig().build(method.module, dims=method.dims, flow=method.flow)
    assert isinstance(built, CFMTraining) and built.module is method.module
    assert CFMTraining(method.module, dims=method.dims, flow=method.flow).config == CFMTrainingConfig()
    method.module.double()
    assert method.dtype is torch.float64


@pytest.mark.parametrize(("noise", "dtype"), [(False, torch.float32), (False, torch.float64), (True, torch.float32)])
def test_loss_regresses_the_linear_velocity(noise, dtype):
    method = cfm(IsotropicGaussianNoiseSamplerConfig() if noise else None)
    method.module.requires_source = not noise
    step = batch(source=not noise, dtype=dtype)
    loss, logs = method.compute_loss(step, generator=gen())

    # Replay the draws: initial noise (if any), then times.
    g = gen()
    x0 = torch.randn(2, 4, generator=g) if noise else step["source_state"]
    t = torch.rand(2, generator=g, dtype=x0.dtype)[:, None]
    x1 = step["target_state"]
    seen_t, seen_x, conditions = method.module.call
    torch.testing.assert_close(seen_t[:, None], t)
    torch.testing.assert_close(seen_x, (1 - t) * x0 + t * x1)
    torch.testing.assert_close(loss, ((x1 - x0) ** 2).mean())
    assert loss.dtype == dtype and not logs["loss"].requires_grad and logs["loss"] == loss
    expected = {**step["target_condition_data"], **step["target_group_data"]}
    expected |= {} if noise else {"source_state": step["source_state"]}
    assert conditions.keys() == expected.keys() and all(conditions[k] is v for k, v in expected.items())


@pytest.mark.parametrize("noise", [False, True])
def test_loss_depends_only_on_generator(noise):
    path = LinearPathConfig(sigma=0.1, sampler_cfg=IsotropicGaussianNoiseSamplerConfig())
    method = cfm(IsotropicGaussianNoiseSamplerConfig() if noise else None, path)

    def loss(seed, global_seed):
        torch.manual_seed(global_seed)
        return method.compute_loss(batch(), generator=gen(seed))[0]

    torch.testing.assert_close(loss(0, 1), loss(0, 2))
    assert not torch.allclose(loss(0, 1), loss(1, 1))


@pytest.mark.parametrize(("width", "noise"), [(4, False), (999, True), (None, True)])
def test_endpoints(width, noise):
    source = None if width is None else torch.randn(3, width)
    target = torch.ones(3, 4)
    method = cfm(IsotropicGaussianNoiseSamplerConfig() if noise else None)
    x0, x1 = method.sample_endpoints(FlowInputs(source, {}), target, generator=gen())
    assert x1 is target
    if noise:
        torch.testing.assert_close(x0, torch.randn(target.shape, generator=gen()))
    else:
        assert x0 is source


@pytest.mark.parametrize("path_cls", [LinearPathConfig, TrigPathConfig])
def test_bridge_gradients_stay_finite(path_cls):
    method = cfm(path=path_cls(sigma=0.5, sampler_cfg=IsotropicGaussianNoiseSamplerConfig()))
    x = torch.zeros(8192, 4, requires_grad=True)
    step = {"source_state": x, "target_state": x, "target_condition_data": None, "target_group_data": None}
    loss, _ = method.compute_loss(step, generator=gen(42))
    t = method.module.call[0]
    torch.testing.assert_close(t, torch.rand(t.shape, generator=gen(42)), atol=0, rtol=0)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
