"""Direct prediction uses the supplied inputs, independently of training selectors."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from anndata.acc import A
from tests.test_obs_conditions import _panels
from tests.test_obs_conditions import _spec as panel_spec
from tests.test_source_sample_rep import _spec as two_space_spec
from tests.test_source_sample_rep import _two_spaces

from sckitflow import ModelConfig
from sckitflow.core._types import PredictionData
from sckitflow.core.methods import CFMTrainingConfig, ODEInferenceConfig
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig, SetEncoderConfig
from sckitflow.data import DataManagerConfig, GroupConditionConfig, TargetConditionConfig


def _model(*, noise=True, conditional=False):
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


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_cross_two_spaces(device):
    ctrl, pert = _two_spaces()
    model = two_space_spec().build([ctrl, pert])
    model.module.to(device).train()
    cells = ctrl[:2].copy()
    del cells.obs["drug"]
    del cells.uns["drug"]
    drug = pert.obs["drug"].iloc[0]
    table = pd.DataFrame({"drug": [drug, drug]}, index=["a", "b"])
    pred = model.predict(cells, conditions=table, n_samples=3, batch_size=1)
    assert pred.shape == (12, 6)
    assert list(pred.obs.source_obs_name) == list(cells.obs_names.repeat(3)) * 2
    assert list(pred.obs.sample_idx) == [0, 1, 2] * 4
    assert list(pred.obs.condition_id) == ["a"] * 6 + ["b"] * 6
    assert model.module.training and model.inference_method.config.n_samples == 1
    assert np.isfinite(pred.X).all()
    assert not np.array_equal(pred.X[0], pred.X[1])
    np.testing.assert_array_equal(pred.X, model.predict(cells, conditions=table, n_samples=3, batch_size=1).X)


def test_input_only():
    ctrl, pert = _panels()
    model = panel_spec().build([ctrl, pert])
    cells = ctrl[:4].copy()
    cells.obs["drug"] = pert.obs["drug"].iloc[0]
    pred = model.predict(cells)
    assert list(pred.obs.source_obs_name) == list(cells.obs_names)
    with pytest.raises(ValueError, match="source-only"):
        model.predict(ctrl, conditions={"voltage": 0})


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
    assert list(pred.obs.input_idx) == [0, 0, 1, 1, 2, 2, 3, 3]
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, -1], pred.X)
    with pytest.raises(ValueError, match="drug"):
        model.predict(conditions={"dose": 1.0})


def test_source_start():
    model, data = _model(noise=False)
    data.X[:] = np.arange(8).reshape(4, 2)
    np.testing.assert_array_equal(model.predict(data).X, data.X)
    with pytest.raises(ValueError, match="deterministic"):
        model.predict(data, n_samples=2)
    # Without a source selector the flow trained from noise, so it can still draw without inputs.
    assert model.predict(n_samples=2).n_obs == 2


def test_reconstruction():
    model, data = _model()

    class Reconstruction:
        def predict(self, step_data, *, generator):
            return PredictionData(X=step_data["target_state"] + 1)

    reconstructed = replace(model, inference_method=Reconstruction())
    np.testing.assert_array_equal(reconstructed.predict(data, batch_size=2).X, data.X + 1)
    with pytest.raises(ValueError, match="input cells"):
        reconstructed.predict()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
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


def test_design_does_not_change_input_and_rejects_ambiguous_values():
    model, data = _model(conditional=True)
    before = data.obs.copy()
    model.predict(data, conditions={"drug": "B"})
    pd.testing.assert_frame_equal(data.obs, before)
    with pytest.raises(ValueError, match="scalar"):
        model.predict(data, conditions={"drug": ["A", "B", "A", "B"]})
    with pytest.raises(ValueError, match="positive"):
        model.predict(data, n_samples=0)
    with pytest.raises(ValueError, match="positive"):
        model.predict(data, n_samples=True)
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


def test_separate_source_layer_checks_input_marker_order():
    ctrl, pert = _two_spaces()
    spec = two_space_spec()
    data = spec.data.model_copy(update={"source_sample_rep": A.X})
    model = spec.model_copy(update={"data": data}).build([ctrl, pert])
    cells = ctrl[:2].copy()
    cells.obs["drug"] = pert.obs["drug"].iloc[0]
    assert model.predict(cells).shape == (2, 6)
    with pytest.raises(ValueError, match="feature order"):
        model.predict(cells[:, ::-1])


def test_unknown_embedding_value():
    model, _ = _model(conditional=True)
    with pytest.raises(KeyError, match="'C'.*built from"):
        model.predict(conditions={"drug": "C", "dose": 1.0})


@pytest.mark.parametrize(
    ("adata", "conditions", "error", "match"),
    [
        (AnnData(np.zeros((0, 2), dtype=np.float32)), None, ValueError, "cannot be empty"),
        (None, [("drug", "A")], TypeError, "mapping or DataFrame"),
        (None, pd.DataFrame({"drug": []}), ValueError, "at least one setting"),
        (None, {"drug": None, "dose": 1.0}, ValueError, "Missing values"),
        (AnnData(np.zeros((2, 2), dtype=np.float32), obs={"drug": [None, None]}), None, ValueError, "Missing group"),
    ],
)
def test_rejects_invalid_requests(adata, conditions, error, match):
    model, _ = _model(conditional=True)
    with pytest.raises(error, match=match):
        model.predict(adata, conditions=conditions)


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
