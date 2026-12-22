"""One initial law and one source policy across matching, CFM, prediction and reload."""

import numpy as np
import pytest
import torch
from anndata import AnnData
from anndata.acc import A
from modelbinder.registry import component
from tests.test_source_sample_rep import _spec, _two_spaces

from sckitflow import Model, ModelConfig
from sckitflow._samplers import IsotropicGaussianNoiseSamplerConfig
from sckitflow.core.coupling import IndependentCouplingConfig
from sckitflow.core.methods import (
    CFMTrainingConfig,
    FlowConfig,
    InitialDistributionConfig,
    MatchedTrainingConfig,
    ODEInferenceConfig,
    SourceInitialConfig,
    UniformTimeSamplerConfig,
)
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig, SetEncoderConfig
from sckitflow.core.probability_paths import (
    EncDecPath,
    GaussianBridgePathConfig,
    LinearPath,
    LinearPathConfig,
    TrigPath,
)
from sckitflow.data import DataManagerConfig, SourceConditionConfig


def cells():
    data = AnnData(np.arange(16, dtype=np.float32).reshape(8, 2))
    data.obs["arm"] = ["source"] * 4 + ["target"] * 4
    return data


def spec(initial, *, condition=False):
    encoder = MLPEncoderConfig(mlp=MLPConfig(hidden_dims=(8,)), output_dim=4)
    context = SetEncoderConfig(output_dim=4, continuous_input_layers={"source_state": encoder}) if condition else None
    return ModelConfig(
        data=DataManagerConfig(target_sample_rep=A.X, source={"arm": "source"}, target_group_by=("arm",)),
        module=NeuralVelocityConfig(condition_encoder=context),
        flow=FlowConfig(initial=initial),
        training=MatchedTrainingConfig(method=CFMTrainingConfig(), coupling=IndependentCouplingConfig()),
        inference=ODEInferenceConfig(n_steps=3, return_trajectory=True),
    )


@pytest.mark.parametrize("condition", [False, True])
def test_transport(condition, tmp_path):
    data = cells()
    cfg = spec(SourceInitialConfig(), condition=condition)
    model = cfg.build(data)
    assert model.training_method.method.flow is model.inference_method.flow
    pred = model.predict(data[:4])
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, 0], data.X[:4])
    with pytest.raises(ValueError, match="input cells|source observations"):
        model.predict()
    with pytest.raises(ValueError, match="deterministic"):
        model.predict(data[:4], n_samples=2)
    model.save_pretrained(tmp_path / "flow")
    restored = Model.from_pretrained(tmp_path / "flow", data)
    assert restored.spec.flow == cfg.flow
    np.testing.assert_array_equal(restored.predict(data[:4]).X, pred.X)


def test_shared_path():
    noise = IsotropicGaussianNoiseSamplerConfig()
    flow = FlowConfig(initial=noise, path=LinearPathConfig(sigma=0.25, sampler_cfg=noise))
    cfg = unpaired(noise).model_copy(update={"flow": flow})
    model = ModelConfig.from_spec(cfg.to_spec()).build(cells())
    assert model.training_method.config == cfg.training
    assert model.training_method.probability_path.sigma == 0.25


def test_conditional_noise():
    data = cells()
    cfg = spec(IsotropicGaussianNoiseSamplerConfig(), condition=True)
    model = ModelConfig.from_spec(cfg.to_spec()).build(data)
    a = model.predict(data[:4], n_samples=3, seed=12)
    b = model.predict(data[3::-1], n_samples=3, seed=12)
    assert a.shape == (12, 2)
    np.testing.assert_array_equal(a.obsm["trajectory"][:, 0], b.obsm["trajectory"][:, 0])
    assert not np.array_equal(a.X, b.X)
    assert list(a.obs.source_idx) == list(np.repeat(np.arange(4), 3))


def unpaired(initial, source=None):
    return spec(initial).model_copy(
        update={"training": CFMTrainingConfig(), "data": DataManagerConfig(target_sample_rep=A.X, source=source)}
    )


def test_unconditional_noise():
    model = unpaired(IsotropicGaussianNoiseSamplerConfig()).build(cells())
    assert model.predict(n_samples=5, batch_size=2).shape == (5, 2)
    with pytest.raises(ValueError, match="does not use input cells"):
        model.predict(cells())
    assert model.predict(cells(), guidance=lambda field, batch: field).shape == (8, 2)


@pytest.mark.parametrize("config", [CFMTrainingConfig, ODEInferenceConfig])
@pytest.mark.parametrize("field", ["generate_from_noise", "noise_sampler", "probability_path"])
def test_removed_method_fields_rejected(config, field):
    with pytest.raises(ValueError, match=field):
        config(**{field: True})


@component("test.initial.shifted")
class ShiftedConfig(InitialDistributionConfig):
    """A source-dependent start that does not expose the source to the field."""

    shift: float

    requires_source = True

    def build(self):
        def sample(inputs, shape, *, generator, device, dtype):
            return (
                inputs.source[..., :1]
                + self.shift
                + torch.randn(shape, generator=generator, device=device, dtype=dtype)
            )

        return sample


def test_custom_initial_shared_by_loss_and_prediction():
    cfg = spec(ShiftedConfig(shift=5.0))
    model = ModelConfig.from_spec(cfg.to_spec()).build(cells())
    train = model.training_method.method
    infer = model.inference_method
    x = torch.zeros(4, 2)
    batch = {
        "source_state": x,
        "target_state": torch.ones_like(x),
        "target_condition_data": None,
        "target_group_data": None,
    }

    def rng():
        return torch.Generator().manual_seed(7)

    expected = 5 + torch.randn(x.shape, generator=rng())
    for param in model.module.parameters():
        torch.nn.init.zeros_(param)
    loss, _ = train.compute_loss(batch, generator=rng())
    torch.testing.assert_close(loss, (1 - expected).square().mean())
    loss.backward()
    assert any(p.grad is not None for p in model.module.parameters())
    out = infer.predict(batch, generator=rng())
    torch.testing.assert_close(out.X, expected)
    assert infer.flow is train.flow
    with pytest.raises(ValueError, match="source observations"):
        infer.predict({**batch, "source_state": None}, generator=rng())


@pytest.mark.parametrize("path_cls", [LinearPath, TrigPath, EncDecPath])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joint_path_sample(path_cls, dtype):
    path = path_cls(0.25, sampler_cfg=IsotropicGaussianNoiseSamplerConfig())
    t = torch.tensor([1e-6, 0.1, 0.4, 0.8, 1.0 - 1e-6], dtype=dtype, requires_grad=True)
    # A large offset rounds small path perturbations away in float32.
    x = torch.full((5, 2), 1e7, dtype=dtype, requires_grad=True)
    y = x.detach()

    def rng():
        return torch.Generator().manual_seed(11)

    g = rng()
    xt, ut = path.sample(t, x, y, generator=g)
    ref = rng()
    torch.testing.assert_close(xt, path.compute_xt(t, x, y, generator=ref))
    assert torch.equal(g.get_state(), ref.get_state())
    noise = torch.randn(x.shape, dtype=dtype, generator=rng())
    if path_cls is LinearPath:
        dot = 0.25 * (1 - 2 * t) / (2 * torch.sqrt(t * (1 - t)))
        torch.testing.assert_close(ut, y - x + dot[:, None] * noise)
    assert torch.isfinite(ut).all()
    (xt + ut).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(t.grad).all()


def cross_space(initial, *, condition):
    cfg = _spec(module=None if condition else {})
    return cfg.model_copy(
        update={
            "training": cfg.training.model_copy(update={"method": CFMTrainingConfig()}),
            "flow": FlowConfig(initial=initial),
            "inference": ODEInferenceConfig(n_steps=3, n_samples=2, return_trajectory=True),
        }
    )


def test_reserved_source_condition():
    with pytest.raises(ValueError, match="source_state is reserved"):
        DataManagerConfig(target_sample_rep=A.X, conditions={"source_state": SourceConditionConfig(A.X)})


def test_cross_space_flow():
    source, target = _two_spaces()
    cfg = cross_space(IsotropicGaussianNoiseSamplerConfig(), condition=True)
    model = cfg.build([source, target])
    settings = {"drug": target.obs["drug"].iloc[0]}
    pred = model.predict(source[:3], conditions=settings, seed=42)
    assert pred.shape == (6, 6)
    changed = source[:3].copy()
    changed.obsm["X_atac"] *= -1
    other = model.predict(changed, conditions=settings, seed=42)
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, 0], other.obsm["trajectory"][:, 0])
    assert not np.array_equal(pred.X, other.X)
    with pytest.raises(ValueError, match="same state representation"):
        cfg.model_copy(update={"flow": FlowConfig(initial=SourceInitialConfig())}).build([source, target])


def test_flow_rejects_training_settings_in_inference():
    cfg = spec(SourceInitialConfig())

    with pytest.raises(ValueError, match="time_sampler"):
        ODEInferenceConfig(time_sampler=UniformTimeSamplerConfig())
    with pytest.raises(ValueError, match="deterministic"):
        cfg.model_copy(update={"inference": ODEInferenceConfig(n_samples=3)}).build(cells())


@pytest.mark.parametrize("condition", [False, True])
def test_initial_source_is_distinct_from_field_context(monkeypatch, condition):
    x = cells()
    model = spec(SourceInitialConfig(), condition=condition).build(x)

    def bind(*, condition_dict):
        if condition:
            torch.testing.assert_close(condition_dict["source_state"], torch.from_numpy(x.X[:4]))
        else:
            assert "source_state" not in condition_dict
        return lambda t, y: torch.zeros_like(y)

    monkeypatch.setattr(model.module, "get_vf_fn", bind)
    np.testing.assert_array_equal(model.predict(x[:4]).X, x.X[:4])


def test_custom_source_initial_without_field_encoder():
    source, target = _two_spaces()
    cfg = cross_space(ShiftedConfig(shift=1.0), condition=False)
    model = cfg.build([source, target])
    a = source[:3].copy()
    b = a.copy()
    b.obsm["X_atac"][:, 0] += 2
    settings = {"drug": target.obs["drug"].iloc[0]}
    starts = [model.predict(c, conditions=settings).obsm["trajectory"][:, 0] for c in (a, b)]
    assert starts[0].shape == (6, 6)
    np.testing.assert_allclose(starts[1] - starts[0], 2, atol=1e-6)


@pytest.mark.parametrize("source", [None, {}])
def test_unpaired_selector(source):
    cfg = unpaired(SourceInitialConfig(), source)
    with pytest.raises(ValueError, match="source selector"):
        cfg.build(cells())


@component("test.initial.constant")
class ConstantConfig(InitialDistributionConfig):
    deterministic = True

    def build(self):
        def sample(inputs, shape, *, generator, device, dtype):
            assert inputs.source is None
            return torch.zeros(shape, device=device, dtype=dtype)

        return sample


def test_initial_only_sees_declared_source():
    model = spec(ConstantConfig(), condition=True).build(cells())
    assert model.predict(cells()[:3]).shape == (3, 2)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_deterministic_draw_count_before_batching(batch_size):
    model = unpaired(ConstantConfig()).build(cells())
    with pytest.raises(ValueError, match="deterministic"):
        model.predict(n_samples=2, batch_size=batch_size)


def test_live_noise_sampler():
    class Factory(IsotropicGaussianNoiseSamplerConfig):
        def build(self):
            def sampler(shape, *, device, dtype, generator):
                return torch.zeros(shape, device=device, dtype=dtype)

            return sampler

    sampler = Factory()
    cfg = spec(sampler, condition=True)
    model = cfg.build(cells())
    train = model.training_method.method
    assert train.flow.initial is model.inference_method.flow.initial


def test_standalone_field_source():
    cfg = spec(IsotropicGaussianNoiseSamplerConfig(), condition=True)
    model = cfg.build(cells())
    method = cfg.inference.build(model.module, dims=model.dims, flow=cfg.flow.build())
    batch = {"source_state": torch.ones(3, 2), "target_condition_data": None, "target_group_data": None}
    assert method.predict(batch, generator=torch.Generator()).X.shape == (3, 2)


@pytest.mark.parametrize("required", [False, True])
def test_custom_field_source(required):
    class Field(torch.nn.Module):
        def forward(self, t, x, *, condition_dict):
            assert ("source_state" in condition_dict) == required
            return torch.zeros_like(x)

        def get_vf_fn(self, *, condition_dict):
            assert ("source_state" in condition_dict) == required
            return lambda t, x: torch.zeros_like(x)

    class Config(NeuralVelocityConfig):
        def build(self, dims):
            field = Field()
            if required:
                field.requires_source = True
            return field

    cfg = spec(IsotropicGaussianNoiseSamplerConfig()).model_copy(update={"module": Config()})
    model = cfg.build(cells())
    x = torch.ones(3, 2)
    batch = {"source_state": x, "target_state": x, "target_condition_data": None, "target_group_data": None}
    model.training_method.method.compute_loss(batch, generator=torch.Generator())
    model.inference_method.predict(batch, generator=torch.Generator())
    model.predict(cells()[:3] if required else None)


def test_gaussian_bridge_flow():
    path = GaussianBridgePathConfig(sigma=0.25)
    assert path.build().sigma_min == 0.01
    with pytest.raises(ValueError, match="standard Gaussian"):
        FlowConfig(initial=SourceInitialConfig(), path=path).build()
    with pytest.raises(ValueError, match="sampler_cfg"):
        GaussianBridgePathConfig(sigma=0.25, sigma_min=0.01, sampler_cfg=IsotropicGaussianNoiseSamplerConfig())
    noise = IsotropicGaussianNoiseSamplerConfig()
    cfg = unpaired(noise).model_copy(update={"flow": FlowConfig(initial=noise, path=path)})
    model = ModelConfig.from_spec(cfg.to_spec()).build(cells())
    assert model.spec.flow.path == path
    batch = {
        "source_state": None,
        "target_state": torch.ones(8, 2),
        "target_condition_data": None,
        "target_group_data": None,
    }
    loss, _ = model.training_method.compute_loss(batch, generator=torch.Generator())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.module.parameters())
    assert np.isfinite(model.predict(n_samples=3).X).all()


def test_gaussian_bridge_uses_the_same_ode_as_linear():
    cfg = spec(IsotropicGaussianNoiseSamplerConfig(), condition=True)
    flow = FlowConfig(initial=cfg.flow.initial, path=GaussianBridgePathConfig(sigma=0.25, sigma_min=0.01))
    model = cfg.model_copy(update={"flow": flow}).build(cells())
    linear = cfg.build(cells())
    linear.module.load_state_dict(model.module.state_dict())
    data = cells()[:4]
    pred = model.predict(data, n_samples=2, seed=42)
    reference = linear.predict(data, n_samples=2, seed=42)
    np.testing.assert_array_equal(pred.obsm["trajectory"], reference.obsm["trajectory"])
