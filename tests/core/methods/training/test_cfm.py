from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import torch

from sckitflow._samplers import (
    IsotropicGaussianNoiseSamplerConfig,
    UniformTimeSamplerConfig,
)
from sckitflow.core.methods import Flow, FlowConfig, FlowInputs, SourceInitialConfig
from sckitflow.core.methods.training._cfm import CFMTraining, CFMTrainingConfig
from sckitflow.core.probability_paths import (
    BasePath,
    LinearPathConfig,
    PathConfig,
    TrigPathConfig,
)
from sckitflow.data._dims import DataDimensions


# -------------------- Helpers and fixtures --------------------
class DummyModule(torch.nn.Module):
    """Velocity field stand-in that records its last call and returns zeros."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.last_call = None

    def forward(self, t, x, condition_dict=None):
        self.last_call = {"t": t, "x": x, "condition_dict": condition_dict}
        return torch.zeros_like(x)


class LinearModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, t, x, condition_dict=None):
        return self.linear(x)


def dummy_probability_path() -> MagicMock:
    """A path that supplies a known training pair."""
    path = MagicMock(spec=BasePath)
    path.sample.side_effect = lambda t, x0, x1, *, generator: (torch.zeros_like(x0), torch.ones_like(x0))
    return path


def _to_path_config(mock: MagicMock) -> PathConfig:
    """Wrap a live path mock in a config whose ``build()`` returns it.

    Subclasses a *concrete* path config (``LinearPathConfig``)
    rather than the family base ``PathConfig``: the base runs a model
    validator that rejects non-member subclasses ("family base; give a spec with
    a 'type', or a member").  Subclassing the concrete member passes that check
    while still letting us override ``build()``.
    """

    class _MockPathConfig(LinearPathConfig):
        def build(self):
            return mock

    return _MockPathConfig(sigma=0.0)


def _to_sampler_config(fn, *, concrete_cls):
    """Wrap a raw sampler callable in a config whose ``build()`` returns it.

    Like ``_to_path_config``, subclass the concrete sampler config so the
    ``SamplerConfig`` family validator accepts it.
    """

    class _CallableSamplerConfig(concrete_cls):
        def build(self):
            return fn

    return _CallableSamplerConfig()


def dummy_time_sampler(shape, *, generator, device=None, dtype=None):
    return torch.full(shape, 0.5, device=device, dtype=dtype)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.fixture
def dims() -> DataDimensions:
    return DataDimensions(
        state_dim=4,
        feature_names=pd.Index([f"f{i}" for i in range(4)]),
        condition_reps_dims={"c1": 3, "g1": 2},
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
def make_cfm(dummy_module, dims):
    def _make(*, probability_path=None, noise=False):
        path = (
            LinearPathConfig(sigma=1.0, sampler_cfg=IsotropicGaussianNoiseSamplerConfig())
            if probability_path is None
            else _to_path_config(probability_path)
        )
        initial = IsotropicGaussianNoiseSamplerConfig() if noise else SourceInitialConfig()
        flow = FlowConfig(initial=initial, path=path).build()
        return CFMTraining(dummy_module, CFMTrainingConfig(), dims=dims, flow=flow)

    return _make


@pytest.fixture
def step_data():
    g = gen(1)
    return {
        "source_state": torch.randn(2, 4, generator=g),
        "target_state": torch.randn(2, 4, generator=g),
        "target_condition_data": {"c1": torch.randn(2, 3, generator=g)},
        "target_group_data": {"g1": torch.randn(2, 2, generator=g)},
    }


# -------------------- Construction --------------------
TRANSPORT = FlowConfig(initial=SourceInitialConfig()).build()


def test_default_config(dims):
    cfm = CFMTraining(DummyModule(), dims=dims, flow=TRANSPORT)
    assert cfm.flow is TRANSPORT
    assert cfm.probability_path is not None
    assert cfm.dims is dims


def test_build_from_config(dummy_module, dims):
    cfm = CFMTrainingConfig().build(dummy_module, dims=dims, flow=TRANSPORT)
    assert isinstance(cfm, CFMTraining)
    assert cfm.module is dummy_module
    assert cfm.dims is dims


def test_placement_tracks_the_module(dims):
    module = DummyModule()
    cfm = CFMTraining(module, dims=dims, flow=TRANSPORT)
    assert cfm.dtype is torch.float32
    module.double()
    assert cfm.dtype is torch.float64


# -------------------- Basic flow --------------------
def test_compute_loss_returns_scalar_and_metrics(make_cfm, step_data):
    loss, meta = make_cfm().compute_loss(step_data, generator=gen())
    assert loss.ndim == 0
    assert not meta["loss"].requires_grad and meta["loss"].item() == pytest.approx(
        loss.item()
    )  # a tensor: no sync per step


def test_compute_loss_calls_module_with_t_xt_cond_source(make_cfm, step_data, dummy_module):
    dummy_module.requires_source = True
    make_cfm().compute_loss(step_data, generator=gen())
    call = dummy_module.last_call
    assert call["t"].shape == (2,)
    assert call["x"].shape == (2, 4)
    assert set(call["condition_dict"]) == {"c1", "g1", "source_state"}
    assert call["condition_dict"]["source_state"] is step_data["source_state"]


# -------------------- Source handling --------------------
def test_compute_loss_handles_none_source(make_cfm, dummy_module):
    step_data = {
        "source_state": None,
        "target_state": torch.randn(2, 4, generator=gen()),
        "target_condition_data": {"c1": torch.randn(2, 3, generator=gen())},
        "target_group_data": {},
    }
    cfm = make_cfm(noise=True)
    loss, _ = cfm.compute_loss(step_data, generator=gen())
    assert torch.isfinite(loss)
    assert "source_state" not in dummy_module.last_call["condition_dict"]


# -------------------- Conditioning --------------------
def test_compute_loss_merges_condition_and_group_data(make_cfm, step_data, dummy_module):
    make_cfm().compute_loss(step_data, generator=gen())
    cond = dummy_module.last_call["condition_dict"]
    torch.testing.assert_close(cond["c1"], step_data["target_condition_data"]["c1"])
    torch.testing.assert_close(cond["g1"], step_data["target_group_data"]["g1"])


# -------------------- Probability path --------------------
def test_probability_path_receives_latent_target_and_generator(make_cfm, step_data):
    path = dummy_probability_path()
    g = gen()
    make_cfm(probability_path=path).compute_loss(step_data, generator=g)

    assert [a.shape for a in path.sample.call_args.args] == [(2,), (2, 4), (2, 4)]
    assert path.sample.call_args.kwargs["generator"] is g


# -------------------- Loss value --------------------
def test_loss_matches_mse_between_predicted_and_target_velocity(step_data, dims):
    class OnesModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

        def forward(self, t, x, condition_dict=None):
            return torch.ones_like(x)

    path = dummy_probability_path()
    path.sample.side_effect = lambda t, x0, x1, *, generator: (torch.zeros_like(x0), 2 * torch.ones_like(x0))
    cfm = CFMTraining(
        OnesModule(),
        flow=FlowConfig(initial=SourceInitialConfig(), path=_to_path_config(path)).build(),
        config=CFMTrainingConfig(
            time_sampler=UniformTimeSamplerConfig(),
        ),
        dims=dims,
    )
    loss, _ = cfm.compute_loss(step_data, generator=gen())
    assert loss.item() == pytest.approx(1.0)


def test_default_path_from_noise_targets_x1_minus_noise(step_data, dims):
    """With no path, generating from noise interpolates linearly from the noise sampler's draw to the target."""
    noise = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    target = step_data["target_state"]
    expected_ut = target - noise

    class RecordingModule(DummyModule):
        def forward(self, t, x, condition_dict=None):
            super().forward(t, x, condition_dict)
            return expected_ut

    calls = []

    def fixed_noise(shape, *, generator, device=None, dtype=None):
        calls.append(shape)
        return noise.to(device=device, dtype=dtype)

    module = RecordingModule()
    cfm = CFMTraining(
        module,
        CFMTrainingConfig(
            time_sampler=_to_sampler_config(dummy_time_sampler, concrete_cls=UniformTimeSamplerConfig),
        ),
        flow=FlowConfig(
            initial=_to_sampler_config(fixed_noise, concrete_cls=IsotropicGaussianNoiseSamplerConfig)
        ).build(),
        dims=dims,
    )
    loss, _ = cfm.compute_loss(step_data, generator=gen())

    assert calls == [(2, 4)]
    torch.testing.assert_close(module.last_call["x"], 0.5 * noise + 0.5 * target)
    assert loss.item() == pytest.approx(0.0)  # ut == x1 - latent


def test_initial_state_receives_dims_placement_and_inputs(make_cfm, step_data, dims, dummy_module):
    cfm = make_cfm(noise=True)
    g = gen()
    with patch.object(Flow, "sample", return_value=torch.zeros(2, dims.state_dim)) as draw:
        cfm.compute_loss(step_data, generator=g)
    args, kwargs = draw.call_args
    assert args[0].source is step_data["source_state"]
    assert args[1] == (step_data["target_state"].shape[0], dims.state_dim)
    first_param = next(dummy_module.parameters())
    assert kwargs["device"] == first_param.device
    assert kwargs["dtype"] == first_param.dtype
    assert kwargs["generator"] is g


# -------------------- dtype --------------------
def test_loss_dtype_follows_batch(make_cfm, step_data):
    step_data = {
        k: {kk: vv.double() for kk, vv in v.items()} if isinstance(v, dict) else v.double()
        for k, v in step_data.items()
    }
    loss, _ = make_cfm().compute_loss(step_data, generator=gen())
    assert loss.dtype == torch.float64


# -------------------- Randomness --------------------
@pytest.mark.parametrize("noise", [False, True])
def test_compute_loss_depends_only_on_generator(step_data, dims, noise):
    cfm = CFMTraining(
        LinearModule(),
        CFMTrainingConfig(),
        flow=FlowConfig(
            initial=IsotropicGaussianNoiseSamplerConfig() if noise else SourceInitialConfig(),
            path=LinearPathConfig(sigma=0.1, sampler_cfg=IsotropicGaussianNoiseSamplerConfig()),
        ).build(),
        dims=dims,
    )

    def loss(seed, global_seed):
        torch.manual_seed(global_seed)
        return cfm.compute_loss(step_data, generator=gen(seed))[0]

    torch.testing.assert_close(loss(0, 1), loss(0, 2))
    assert not torch.allclose(loss(0, 1), loss(1, 1))


@pytest.mark.parametrize(("width", "noise"), [(4, False), (999, True), (None, True)])
def test_endpoints_use_flow_width(make_cfm, dims, width, noise):
    source = None if width is None else torch.randn(3, width)
    target = torch.ones(3, dims.state_dim)
    train = make_cfm(noise=noise)
    x0, x1 = train.sample_endpoints(FlowInputs(source, {}), target, generator=gen())
    assert x1 is target
    if noise:
        torch.testing.assert_close(x0, torch.randn(target.shape, generator=gen()))
    else:
        assert x0 is source


@pytest.mark.parametrize("path_cls", [LinearPathConfig, TrigPathConfig])
def test_bridge_time_interval(path_cls, dims, dummy_module):
    path = path_cls(sigma=0.5, sampler_cfg=IsotropicGaussianNoiseSamplerConfig())
    flow = FlowConfig(initial=SourceInitialConfig(), path=path).build()
    method = CFMTraining(dummy_module, flow=flow, dims=dims)
    x = torch.zeros(8192, dims.state_dim, requires_grad=True)
    batch = {"source_state": x, "target_state": x, "target_condition_data": None, "target_group_data": None}
    loss, _ = method.compute_loss(batch, generator=gen(42))
    t = dummy_module.last_call["t"]
    torch.testing.assert_close(t, torch.rand(t.shape, generator=gen(42)), atol=0, rtol=0)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
