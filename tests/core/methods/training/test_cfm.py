import pytest
import torch
from tests.data.shared import data_dims

from sckitflow.core.methods import (
    CFMTraining,
    CFMTrainingConfig,
    FlowConfig,
)
from sckitflow.core.probability_paths import (
    AffinePathConfig,
    BridgeNoiseConfig,
    LinearInterpolantConfig,
    NoiseStartConfig,
    SourceStartConfig,
    TrigInterpolantConfig,
)


class Field(torch.nn.Module):
    def __init__(self, has_source_encoder=False):
        super().__init__()
        self.has_source_encoder = has_source_encoder
        self.linear = torch.nn.Linear(1, 1)  # gives the method a device and dtype
        self.call = None

    def forward(self, t, x, condition_dict=None, source=None):
        self.call = t, x, condition_dict, source
        return torch.zeros_like(x)


def cfm(role="start", **path):
    start = SourceStartConfig() if role == "start" else NoiseStartConfig()
    flow = FlowConfig(source_role=role, path=AffinePathConfig(start=start, **path)).build()
    return CFMTraining(Field(role == "condition"), CFMTrainingConfig(), dims=data_dims(), flow=flow)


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


@pytest.mark.parametrize(
    ("role", "dtype"),
    [("start", torch.float32), ("start", torch.float64), ("none", torch.float32), ("condition", torch.float32)],
)
def test_loss_regresses_the_linear_velocity(role, dtype):
    method = cfm(role)
    step = batch(source=role != "none", dtype=dtype)
    loss, logs = method.compute_loss(step, generator=gen())

    # Replay the draws: initial noise (if any), then times.
    g = gen()
    x0 = step["source_state"] if role == "start" else torch.randn(2, 4, generator=g)
    t = torch.rand(2, generator=g, dtype=x0.dtype)[:, None]
    x1 = step["target_state"]
    seen_t, seen_x, conditions, source = method.module.call
    torch.testing.assert_close(seen_t[:, None], t)
    torch.testing.assert_close(seen_x, (1 - t) * x0 + t * x1)
    torch.testing.assert_close(loss, ((x1 - x0) ** 2).mean())
    assert loss.dtype == dtype and not logs["loss"].requires_grad and logs["loss"] == loss
    expected = {**step["target_condition_data"], **step["target_group_data"]}
    assert conditions.keys() == expected.keys() and all(conditions[k] is v for k, v in expected.items())
    assert source is (step["source_state"] if role == "condition" else None)


@pytest.mark.parametrize("noise", [False, True])
def test_loss_depends_only_on_generator(noise):
    method = cfm("none" if noise else "start", noise=BridgeNoiseConfig(sigma=0.1))

    def loss(seed, global_seed):
        torch.manual_seed(global_seed)
        return method.compute_loss(batch(), generator=gen(seed))[0]

    torch.testing.assert_close(loss(0, 1), loss(0, 2))
    assert not torch.allclose(loss(0, 1), loss(1, 1))


@pytest.mark.parametrize(("width", "noise"), [(4, False), (999, True), (None, True)])
def test_start_draws(width, noise):
    source = None if width is None else torch.randn(3, width)
    flow = cfm("none" if noise else "start").flow
    x0 = flow.path.start.sample(source, (3, 4), device=None, dtype=torch.float32, generator=gen())
    if noise:
        torch.testing.assert_close(x0, torch.randn(3, 4, generator=gen()))
    else:
        assert x0 is source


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


@pytest.mark.parametrize(
    ("role", "encoder", "start", "match"),
    [
        ("condition", False, NoiseStartConfig(), "needs a source_encoder"),
        ("none", True, NoiseStartConfig(), "source_encoder on the field needs"),
        ("start", True, SourceStartConfig(), "source_encoder on the field needs"),
        ("start", True, SourceStartConfig(sigma=0.5), None),
    ],
    ids=["condition without encoder", "none with encoder", "exact start with encoder", "noisy start with encoder"],
)
def test_field_must_match_the_role(role, encoder, start, match):
    flow = FlowConfig(source_role=role, path=AffinePathConfig(start=start)).build()
    if match is None:
        CFMTraining(Field(encoder), dims=data_dims(), flow=flow)
        return
    with pytest.raises(ValueError, match=match):
        CFMTraining(Field(encoder), dims=data_dims(), flow=flow)
