"""Direct prediction uses the supplied inputs, independently of training selectors."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from anndata.acc import A

from sckitflow import ModelConfig
from sckitflow.core._types import PredictionData
from sckitflow.core.methods import CFMTrainingConfig, ODEInference, ODEInferenceConfig
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig, SetEncoderConfig
from sckitflow.data import DataManagerConfig, GroupConditionConfig, TargetConditionConfig

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]


def _model(*, noise=True, conditional=False, source=False):
    data = AnnData(np.zeros((4, 2), dtype=np.float32))
    data.obs["drug"] = ["A", "B", "A", "B"]
    data.uns["embeddings"] = {"A": np.ones(2), "B": np.zeros(2)}
    data.obsm["dose"] = np.arange(4, dtype=np.float32)[:, None]
    conditions = {
        "drug": GroupConditionConfig(columns=("drug",), encoding="embeddings"),
        "dose": TargetConditionConfig(A.obsm["dose"]),
    }
    layer = MLPEncoderConfig(mlp=MLPConfig(), output_dim=4)
    encoder = SetEncoderConfig(
        output_dim=4, categorical_input_layers={"drug": layer}, continuous_input_layers={"dose": layer}
    )
    spec = ModelConfig(
        data=DataManagerConfig(
            target_sample_rep=A.X,
            source={"drug": "A"} if source else None,
            target_group_by=("drug",) if conditional else (),
            conditions=conditions if conditional else {},
        ),
        module=NeuralVelocityConfig(condition_encoder=encoder if conditional else None),
        training=CFMTrainingConfig(generate_from_noise=noise),
        inference=ODEInferenceConfig(
            n_steps=2, n_samples=2 if noise else None, generate_from_noise=noise, return_trajectory=True
        ),
    )
    model = spec.build(data)
    if not conditional:
        for param in model.module.parameters():
            torch.nn.init.zeros_(param)
    return model, data


class _Reconstruction:
    def predict(self, step_data, *, generator):
        return PredictionData(X=step_data["target_state"] + 1)


def test_generate_noise_and_trajectories():
    model, _ = _model()
    pred = model.predict(n_samples=7, batch_size=3)
    assert pred.shape == (7, 2)
    assert list(pred.obs.sample_idx) == list(range(7))
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, -1], pred.X)
    assert not np.array_equal(pred.X[:3], pred.X[3:6])


def test_generate_conditions():
    model, data = _model(conditional=True)
    table = pd.DataFrame({"drug": ["A", "B"], "dose": [1.0, 2.0]})
    pred = model.predict(conditions=table, n_samples=3, batch_size=2)
    a, b = [model.predict(conditions={"drug": drug, "dose": 1.0}, seed=42) for drug in ("A", "B")]
    assert not np.array_equal(a.X, b.X)
    assert list(pred.obs.drug) == ["A"] * 3 + ["B"] * 3
    assert list(pred.obs.sample_idx) == [0, 1, 2] * 2
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, -1], pred.X)
    pred = model.predict(data, conditions={"dose": 5.0})
    assert list(pred.obs.drug) == list(data.obs.drug.repeat(2))
    assert list(pred.obs.source_idx) == [0, 0, 1, 1, 2, 2, 3, 3]
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, -1], pred.X)


def test_source_start():
    model, data = _model(noise=False, source=True)
    data.X[:] = np.arange(8).reshape(4, 2)
    np.testing.assert_array_equal(model.predict(data).X, data.X)
    with pytest.raises(ValueError, match="deterministic"):
        model.predict(data, n_samples=2)


def test_noise_model_draws_from_noise_for_input_cells():
    # Without a source selector the flow trained from noise, so input cells do not seed it.
    model, data = _model(noise=False)
    data.X[:] = np.arange(8).reshape(4, 2)
    pred = model.predict(data, n_samples=2)
    assert list(pred.obs.source_idx) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert not np.array_equal(pred.X[::2], data.X)
    assert model.predict(n_samples=2).n_obs == 2


def test_reconstruction():
    model, data = _model()
    reconstructed = replace(model, inference_method=_Reconstruction())
    np.testing.assert_array_equal(reconstructed.predict(data, batch_size=2).X, data.X + 1)
    for kwargs in ({}, {"adata": data, "n_samples": 2}, {"adata": data, "guidance": lambda vf, cells: vf}):
        with pytest.raises(ValueError, match="Custom reconstruction"):
            reconstructed.predict(**kwargs)


def test_rejects_predictions_of_the_wrong_shape():
    model, data = _model()

    class Narrow:
        def predict(self, step_data, *, generator):
            return PredictionData(X=step_data["target_state"][:, :1])

    with pytest.raises(ValueError, match="Inference returned"):
        replace(model, inference_method=Narrow()).predict(data)


def test_checks_input_state_width():
    model, data = _model()
    data.obsm["pca"] = np.zeros((4, 2), dtype=np.float32)
    cfg = model.spec.data.model_copy(update={"target_sample_rep": A.obsm["pca"]})
    model = replace(model.spec.model_copy(update={"data": cfg}).build(data), inference_method=_Reconstruction())
    data.obsm["pca"] = np.zeros((4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected 2 input features"):
        model.predict(data)


def test_refuses_a_fixed_latent():
    model, _ = _model()
    method = ODEInference(model.module, model.inference_method.config, dims=model.dims, latent=torch.zeros(1, 2))
    with pytest.raises(ValueError, match="fixed latent"):
        replace(model, inference_method=method).predict()


@pytest.mark.parametrize("device", DEVICES)
def test_guided_inverse(device):
    model, data = _model()
    model.module.to(device)
    data = AnnData(np.arange(4, dtype=np.float32)[:, None])

    def guide(velocity, cells):
        observed = torch.as_tensor(np.asarray(cells.X), device=device)

        def field(t, x):
            with torch.enable_grad():
                state = x.detach().requires_grad_()
                v = velocity(t, state)
                estimate = state + (1 - t) * v
                loss = 0.5 * (estimate[..., :1] - observed).square().sum()
                (grad,) = torch.autograd.grad(loss, state)
                return (v - grad).detach()

        return field

    # A single Euler step with a zero field projects onto the measured first coordinate.
    guided = model.predict(data, guidance=guide, n_samples=3, batch_size=2)
    plain = model.predict(data, n_samples=3, batch_size=2)
    np.testing.assert_allclose(guided.X[:, 0], np.repeat(np.arange(4), 3), atol=1e-6)
    np.testing.assert_array_equal(guided.X[:, 1], plain.X[:, 1])


def test_conditions_leave_input_unchanged_and_accept_numpy_counts():
    model, data = _model(conditional=True)
    before = data.obs.copy()
    model.predict(data, conditions={"drug": "B"})
    pd.testing.assert_frame_equal(data.obs, before)
    assert model.predict(data, n_samples=np.int64(3), batch_size=np.int64(2)).n_obs == 12


def test_conditions_reach_the_field_and_stay_aligned(monkeypatch):
    model, cells = _model(conditional=True)

    def bind(*, condition_dict, source):
        assert source is None
        offset = condition_dict["drug"][..., 0, :1] + condition_dict["dose"]
        return lambda t, state: offset.expand_as(state)

    monkeypatch.setattr(model.module, "get_vf_fn", bind)
    pred = model.predict(cells, batch_size=2)
    shift = pred.X - pred.obsm["trajectory"][:, 0]
    np.testing.assert_allclose(shift[:, 0], np.repeat([1.0, 1.0, 3.0, 3.0], 2), atol=1e-6)


def test_guidance_error_restores_module_mode():
    model, _ = _model()
    model.module.train()

    def fail(velocity, cells):
        raise RuntimeError("guidance failed")

    with pytest.raises(RuntimeError, match="guidance failed"):
        model.predict(guidance=fail)
    assert model.module.training


def test_source_transport_requires_input_cells():
    data = AnnData(np.zeros((4, 2), dtype=np.float32), obs={"drug": ["ctrl", "ctrl", "A", "A"]})
    model = ModelConfig(
        data=DataManagerConfig(target_sample_rep=A.X, source={"drug": "ctrl"}),
        module=NeuralVelocityConfig(),
        training=CFMTrainingConfig(),
        inference=ODEInferenceConfig(n_steps=2),
    ).build(data)
    with pytest.raises(ValueError, match="input cells"):
        model.predict()


@pytest.mark.parametrize(
    ("kwargs_for", "error", "match"),
    [
        (lambda data: {"adata": data[:0]}, ValueError, "cannot be empty"),
        (lambda data: {"adata": data, "n_samples": 0}, ValueError, "positive"),
        (lambda data: {"adata": data, "n_samples": True}, ValueError, "positive"),
        (lambda data: {"conditions": [("drug", "A")]}, TypeError, "mapping or DataFrame"),
        (lambda data: {"conditions": pd.DataFrame({"drug": []})}, ValueError, "at least one condition"),
        (lambda data: {"conditions": {"drug": "A"}}, ValueError, "requires input cells"),
        (lambda data: {"conditions": {"drug": "A", "dose": [1.0, 2.0]}}, ValueError, "Expected 1 features"),
        (lambda data: {"conditions": {"drug": None, "dose": 1.0}}, ValueError, "Missing values"),
        (lambda data: {"conditions": {"dose": 1.0}}, ValueError, "drug"),
        (lambda data: {"conditions": {"drug": "C", "dose": 1.0}}, KeyError, "'C'.*built from"),
        (lambda data: {"adata": data, "conditions": {"drug": ["A", "B", "A", "B"]}}, ValueError, "scalar"),
        (lambda data: {"adata": data, "conditions": {"voltage": 0}}, ValueError, "source-only"),
        (
            lambda data: {"adata": AnnData(data.X[:2], obs={"drug": [None, None]})},
            ValueError,
            "Missing group",
        ),
    ],
)
def test_rejects_invalid_requests(kwargs_for, error, match):
    model, data = _model(conditional=True)
    with pytest.raises(error, match=match):
        model.predict(**kwargs_for(data))


def test_condition_names_cannot_shadow_prediction_columns():
    model, data = _model(conditional=True)
    conditions = {**model.spec.data.conditions, "sample_idx": TargetConditionConfig(A.obsm["dose"])}
    cfg = model.spec.data.model_copy(update={"conditions": conditions})
    model = replace(model, spec=model.spec.model_copy(update={"data": cfg}))
    with pytest.raises(ValueError, match="overlap prediction metadata"):
        model.predict(data)


def test_condition_override_is_unambiguous():
    model, data = _model(conditional=True)
    conditions = {"group": model.spec.data.conditions["drug"], "drug": TargetConditionConfig(A.obsm["dose"])}
    cfg = model.spec.data.model_copy(update={"conditions": conditions})
    model = replace(model, spec=model.spec.model_copy(update={"data": cfg}))
    with pytest.raises(ValueError, match="Ambiguous"):
        model.predict(data, conditions={"drug": "A"})


def test_layer_condition_checks_marker_order():
    model, data = _model(conditional=True)
    cfg = model.spec.data.model_copy(
        update={"conditions": {**model.spec.data.conditions, "dose": TargetConditionConfig(A.X)}}
    )
    model = model.spec.model_copy(update={"data": cfg}).build(data)
    with pytest.raises(ValueError, match="feature order"):
        model.predict(data[:, ::-1])
