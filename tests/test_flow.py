"""One source role across matching, CFM, prediction and reload."""

import numpy as np
import pytest
import torch
from anndata import AnnData
from anndata.acc import A
from tests.test_source_sample_rep import _spec, _two_spaces

from sckitflow import Model, ModelConfig
from sckitflow.core._types import new_step_data
from sckitflow.core.coupling import ExactCouplingConfig, GromovWassersteinCouplingConfig, IndependentCouplingConfig
from sckitflow.core.methods import (
    CFMTrainingConfig,
    FlowConfig,
    MatchedTrainingConfig,
    ODEInferenceConfig,
    UniformTimeSamplerConfig,
)
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig
from sckitflow.core.probability_paths import (
    AffinePathConfig,
    BridgeNoiseConfig,
    ConstantNoiseConfig,
    GaussianBridgePathConfig,
    NoiseStartConfig,
    SourceStartConfig,
)
from sckitflow.data import DataManagerConfig, GroupConditionConfig, LabelEncoderConfig


def cells():
    data = AnnData(np.arange(16, dtype=np.float32).reshape(8, 2))
    data.obs["arm"] = ["source"] * 4 + ["target"] * 4
    return data


def spec(role):
    encoder = MLPEncoderConfig(mlp=MLPConfig(hidden_dims=(8,)), output_dim=4)
    return ModelConfig(
        data=DataManagerConfig(target_sample_rep=A.X, source={"arm": "source"}, target_group_by=("arm",)),
        module=NeuralVelocityConfig(source_encoder=encoder if role == "condition" else None),
        flow=FlowConfig(source_role=role, path=start_path(role)),
        training=MatchedTrainingConfig(method=CFMTrainingConfig(), coupling=IndependentCouplingConfig()),
        inference=ODEInferenceConfig(n_steps=3, return_trajectory=True),
    )


def start_path(role):
    return AffinePathConfig(start=SourceStartConfig() if role == "start" else NoiseStartConfig())


def unpaired(role, source=None):
    return spec(role).model_copy(
        update={"training": CFMTrainingConfig(), "data": DataManagerConfig(target_sample_rep=A.X, source=source)}
    )


def test_transport(tmp_path):
    data = cells()
    cfg = spec("start")
    model = cfg.build(data)
    assert model.training_method.method.flow.path.start is model.inference_method.initial_distribution
    pred = model.predict(data[:4])
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, 0], data.X[:4])
    with pytest.raises(ValueError, match="source observations"):
        model.predict()
    with pytest.raises(ValueError, match="deterministic"):
        model.predict(data[:4], n_samples=2)
    model.save_pretrained(tmp_path / "flow")
    restored = Model.from_pretrained(tmp_path / "flow", data)
    assert restored.spec.flow == cfg.flow
    np.testing.assert_array_equal(restored.predict(data[:4]).X, pred.X)


def test_shared_path():
    flow = FlowConfig(
        source_role="none", path=AffinePathConfig(start=NoiseStartConfig(), noise=BridgeNoiseConfig(sigma=0.25))
    )
    cfg = unpaired("none").model_copy(update={"flow": flow})
    model = ModelConfig.from_spec(cfg.to_spec()).build(cells())
    assert model.training_method.config == cfg.training
    assert model.training_method.probability_path.noise.sigma == 0.25


def test_conditional_noise():
    data = cells()
    model = ModelConfig.from_spec(spec("condition").to_spec()).build(data)
    a = model.predict(data[:4], n_samples=3, seed=12)
    b = model.predict(data[3::-1], n_samples=3, seed=12)
    assert a.shape == (12, 2)
    np.testing.assert_array_equal(a.obsm["trajectory"][:, 0], b.obsm["trajectory"][:, 0])
    assert not np.array_equal(a.X, b.X)
    assert list(a.obs.source_idx) == list(np.repeat(np.arange(4), 3))


def test_unconditional_noise():
    model = unpaired("none").build(cells())
    assert model.predict(n_samples=5, batch_size=2).shape == (5, 2)
    with pytest.raises(ValueError, match="does not use input cells"):
        model.predict(cells())
    assert model.predict(cells(), guidance=lambda field, batch: field).shape == (8, 2)


def test_unconditional_noise_paired_with_the_target(monkeypatch):
    exact = MatchedTrainingConfig(method=CFMTrainingConfig(), coupling=ExactCouplingConfig())
    cfg = unpaired("none").model_copy(update={"training": exact})
    model = cfg.build(cells())
    assert not model.dims.has_source and spec("start").build(cells()).dims.has_source
    inner, seen = model.training_method.method, {}
    compute_loss = inner.compute_loss

    def spy(step_data, *, generator, x0=None):
        seen["x0"] = x0
        return compute_loss(step_data, generator=generator, x0=x0)

    monkeypatch.setattr(inner, "compute_loss", spy)
    model.training_method.compute_loss(new_step_data(target_state=torch.randn(4, 2)), generator=torch.Generator())
    assert seen["x0"].shape == (4, 2)
    assert model.predict(n_samples=5, batch_size=2).shape == (5, 2)


@pytest.mark.parametrize(
    ("coupling", "method", "match"),
    [
        (GromovWassersteinCouplingConfig(), CFMTrainingConfig(), "paired with the target on the state"),
        (
            ExactCouplingConfig(),
            MatchedTrainingConfig(method=CFMTrainingConfig(), coupling=IndependentCouplingConfig()),
            "CFMTrainingConfig only",
        ),
    ],
    ids=["across spaces", "nested"],
)
def test_noise_pairing_rejects(coupling, method, match):
    cfg = unpaired("none").model_copy(update={"training": MatchedTrainingConfig(method=method, coupling=coupling)})
    with pytest.raises(ValueError, match=match):
        cfg.build(cells())


@pytest.mark.parametrize("config", [CFMTrainingConfig, ODEInferenceConfig])
@pytest.mark.parametrize("field", ["generate_from_noise", "noise_sampler", "probability_path"])
def test_removed_method_fields_rejected(config, field):
    with pytest.raises(ValueError, match=field):
        config(**{field: True})


@pytest.mark.parametrize(
    ("role", "start", "match"),
    [("start", NoiseStartConfig(), "SourceStartConfig"), ("none", SourceStartConfig(), "NoiseStartConfig")],
)
def test_start_must_match_the_role(role, start, match):
    with pytest.raises(ValueError, match=match):
        FlowConfig(source_role=role, path=AffinePathConfig(start=start))


@pytest.mark.parametrize("role", ["start", "condition", "none"])
def test_flow_round_trips(role):
    flow = FlowConfig(source_role=role, path=start_path(role))
    assert FlowConfig.from_spec(flow.to_spec()) == flow


@pytest.mark.parametrize(
    ("path", "encoder"),
    [
        (AffinePathConfig(start=SourceStartConfig(sigma=0.5)), True),
        (AffinePathConfig(start=SourceStartConfig(), noise=ConstantNoiseConfig(sigma=0.5)), False),
    ],
    ids=["noisy start", "constant noise"],
)
def test_noisy_prediction_start(path, encoder):
    layer = MLPEncoderConfig(mlp=MLPConfig(hidden_dims=(8,)), output_dim=4)
    cfg = spec("start").model_copy(
        update={
            "module": NeuralVelocityConfig(source_encoder=layer if encoder else None),
            "flow": FlowConfig(source_role="start", path=path),
        }
    )
    data = cells()
    model = ModelConfig.from_spec(cfg.to_spec()).build(data)
    pred = model.predict(data[:4], n_samples=3, seed=0)
    assert pred.shape == (12, 2)
    starts = pred.obsm["trajectory"][:, 0]
    assert not np.allclose(starts, np.repeat(data.X[:4], 3, axis=0))
    np.testing.assert_allclose(starts.reshape(4, 3, 2).mean(1), data.X[:4], atol=1.5)


@pytest.mark.parametrize(
    ("role", "encoder", "match"),
    [("condition", False, "needs a source_encoder"), ("start", True, "source_encoder on the field needs")],
)
def test_source_role_must_match_the_field(role, encoder, match):
    layer = MLPEncoderConfig(mlp=MLPConfig(hidden_dims=(8,)), output_dim=4)
    cfg = spec(role).model_copy(update={"module": NeuralVelocityConfig(source_encoder=layer if encoder else None)})
    with pytest.raises(ValueError, match=match):
        cfg.build(cells())


def cross_space(role, *, encoder):
    cfg = _spec(module=None if encoder else {})
    return cfg.model_copy(
        update={
            "training": cfg.training.model_copy(update={"method": CFMTrainingConfig()}),
            "flow": FlowConfig(source_role=role, path=start_path(role)),
            "inference": ODEInferenceConfig(n_steps=3, n_samples=2, return_trajectory=True),
        }
    )


def test_cross_space_flow():
    source, target = _two_spaces()
    cfg = cross_space("condition", encoder=True)
    model = cfg.build([source, target])
    settings = {"drug": target.obs["drug"].iloc[0]}
    pred = model.predict(source[:3], conditions=settings, seed=42)
    assert pred.shape == (6, 6)
    changed = source[:3].copy()
    changed.obsm["X_atac"] *= -1
    other = model.predict(changed, conditions=settings, seed=42)
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, 0], other.obsm["trajectory"][:, 0])
    assert not np.array_equal(pred.X, other.X)
    with pytest.raises(ValueError, match="source encoder"):
        cross_space("none", encoder=False).build([source, target])


def test_flow_rejects_training_settings_in_inference():
    with pytest.raises(ValueError, match="time_sampler"):
        ODEInferenceConfig(time_sampler=UniformTimeSamplerConfig())
    with pytest.raises(ValueError, match="deterministic"):
        spec("start").model_copy(update={"inference": ODEInferenceConfig(n_samples=3)}).build(cells())


@pytest.mark.parametrize("role", ["start", "condition"])
def test_field_sees_the_source_only_as_a_condition(monkeypatch, role):
    x = cells()
    model = spec(role).build(x)

    def bind(*, condition_dict, source=None):
        if role == "condition":
            torch.testing.assert_close(source.reshape(-1, 2), torch.from_numpy(x.X[:4]))
        else:
            assert source is None
        return lambda t, y: torch.zeros_like(y)

    monkeypatch.setattr(model.module, "get_vf_fn", bind)
    pred = model.predict(x[:4])
    if role == "start":
        np.testing.assert_array_equal(pred.X, x.X[:4])


@pytest.mark.parametrize("source", [None, {}])
def test_unpaired_selector(source):
    with pytest.raises(ValueError, match="source selector"):
        unpaired("start", source).build(cells())


def test_standalone_field_source():
    cfg = spec("condition")
    model = cfg.build(cells())
    method = cfg.inference.build(model.module, dims=model.dims, initial_distribution=cfg.flow.build().path.start)
    batch = {"source_state": torch.ones(3, 2), "target_condition_data": None, "target_group_data": None}
    assert method.predict(batch, generator=torch.Generator()).X.shape == (3, 2)


def test_unread_source_selector_raises():
    with pytest.raises(ValueError, match="ignores the selected source cells"):
        spec("none").build(cells())


def test_noise_field_without_encoder_rejects_unused_cells():
    data = cells()
    data.obs["g"] = ["a", "b"] * 4
    condition = GroupConditionConfig(columns=("g",), encoding=LabelEncoderConfig(classes=("a", "b")))
    model = ModelConfig(
        data=DataManagerConfig(target_sample_rep=A.X, target_group_by=("g",), conditions={"g": condition}),
        module=NeuralVelocityConfig(),
        flow=FlowConfig(source_role="none", path=AffinePathConfig(start=NoiseStartConfig())),
        training=CFMTrainingConfig(),
        inference=ODEInferenceConfig(n_steps=3),
    ).build(data)
    with pytest.raises(ValueError, match="does not use input cells"):
        model.predict(data[:4])


def test_source_start_must_match_the_requested_shape():
    flow = FlowConfig(source_role="start", path=AffinePathConfig(start=SourceStartConfig())).build()
    with pytest.raises(ValueError, match="Expected source of shape"):
        flow.path.start.sample(torch.zeros(2, 2), (3, 2), generator=None, device=None, dtype=torch.float32)


def test_gaussian_bridge_flow():
    path = GaussianBridgePathConfig(sigma=0.25)
    with pytest.raises(ValueError, match="SourceStartConfig"):
        FlowConfig(source_role="start", path=path)
    cfg = unpaired("none").model_copy(update={"flow": FlowConfig(source_role="none", path=path)})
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
