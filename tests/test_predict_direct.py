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
from sckitflow.core.methods import (
    CFMTrainingConfig,
    FlowConfig,
    ODEInference,
    ODEInferenceConfig,
)
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig, SetEncoderConfig
from sckitflow.core.probability_paths import AffinePathConfig, NoiseStartConfig, SourceStartConfig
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
            source={"drug": "A"} if source or not noise else None,
            target_group_by=("drug",) if conditional else (),
            conditions=conditions if conditional else {},
        ),
        module=NeuralVelocityConfig(condition_encoder=encoder if conditional else None),
        flow=FlowConfig(
            source_role="none" if noise else "start",
            path=AffinePathConfig(start=NoiseStartConfig() if noise else SourceStartConfig()),
        ),
        training=CFMTrainingConfig(),
        inference=ODEInferenceConfig(n_steps=2, n_samples=2 if noise else None, return_trajectory=True),
    )
    model = spec.build(data)
    if not conditional:
        for param in model.module.parameters():
            torch.nn.init.zeros_(param)
    return model, data


class _Reconstruction:
    def __init__(self, columns=slice(None)):
        self.columns = columns

    def predict(self, step_data, *, generator):
        return PredictionData(X=step_data["target_state"][:, self.columns] + 1)


def _respec(model, data=None, **update):
    """The model with its data spec updated, rebuilt on ``data`` when given."""
    spec = model.spec.model_copy(update={"data": model.spec.data.model_copy(update=update)})
    return replace(model, spec=spec) if data is None else spec.build(data)


@pytest.mark.parametrize(
    ("make", "kwargs", "samples", "sources", "columns"),
    [
        pytest.param(_model, {"n_samples": 7, "batch_size": 3}, list(range(7)), None, {}, id="noise"),
        pytest.param(
            lambda: _model(conditional=True),
            {"conditions": pd.DataFrame({"drug": ["A", "B"], "dose": [1.0, 2.0]}), "n_samples": 3, "batch_size": 2},
            [0, 1, 2] * 2,
            None,
            {"drug": ["A"] * 3 + ["B"] * 3},
            id="condition_table",
        ),
        pytest.param(
            lambda: _model(conditional=True),
            {"cells": True, "conditions": {"dose": 5.0}},
            [0, 1] * 4,
            [0, 0, 1, 1, 2, 2, 3, 3],
            {"drug": ["A", "A", "B", "B"] * 2},
            id="cells_and_condition",
        ),
        pytest.param(
            lambda: _model(conditional=True),
            {"cells": True, "n_samples": np.int64(3), "batch_size": np.int64(2)},
            [0, 1, 2] * 4,
            np.repeat(range(4), 3),
            {},
            id="numpy_counts",
        ),
    ],
)
def test_output_layout(make, kwargs, samples, sources, columns):
    model, data = make()
    before = data.obs.copy()
    kwargs = dict(kwargs)
    if kwargs.pop("cells", False):
        kwargs["adata"] = data
    pred = model.predict(**kwargs)
    assert pred.shape == (len(samples), 2)
    assert list(pred.obs.sample_idx) == samples
    if sources is None:
        assert "source_idx" not in pred.obs
    else:
        assert list(pred.obs.source_idx) == list(sources)
    for column, values in columns.items():
        assert list(pred.obs[column]) == values
    assert len(np.unique(pred.X, axis=0)) == len(pred)  # every batch draws its own noise
    np.testing.assert_array_equal(pred.obsm["trajectory"][:, -1], pred.X)
    pd.testing.assert_frame_equal(data.obs, before)


def test_source_start():
    model, data = _model(noise=False)
    data.X[:] = np.arange(8).reshape(4, 2)
    np.testing.assert_array_equal(model.predict(data).X, data.X)
    with pytest.raises(ValueError, match="deterministic"):
        model.predict(data, n_samples=2)
    with pytest.raises(ValueError, match="requires source observations"):
        model.predict()


def test_reconstruction():
    model, data = _model()
    np.testing.assert_array_equal(_reconstructing(model).predict(data, batch_size=2).X, data.X + 1)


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
    plain = model.predict(data, guidance=lambda field, batch: field, n_samples=3, batch_size=2)
    np.testing.assert_allclose(guided.X[:, 0], np.repeat(np.arange(4), 3), atol=1e-6)
    np.testing.assert_array_equal(guided.X[:, 1], plain.X[:, 1])


def test_conditions_reach_the_field_and_stay_aligned(monkeypatch):
    model, cells = _model(conditional=True)

    def bind(*, condition_dict, source=None):
        assert "source_state" not in condition_dict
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
        (lambda data: {"adata": AnnData(data.X[:2], obs={"drug": [None, None]})}, ValueError, "Missing group"),
    ],
)
def test_rejects_invalid_requests(kwargs_for, error, match):
    model, data = _model(conditional=True)
    with pytest.raises(error, match=match):
        model.predict(**kwargs_for(data))


BASES = {"noise": {}, "source": {"noise": False, "source": True}, "conditional": {"conditional": True}}
DOSE = TargetConditionConfig(A.obsm["dose"])


def _reconstructing(model, columns=slice(None)):
    return replace(model, inference_method=_Reconstruction(columns))


def _wider_input(model, data):
    data.obsm["pca"] = np.zeros((4, 2), dtype=np.float32)
    model = _reconstructing(_respec(model, data, target_sample_rep=A.obsm["pca"]))
    data.obsm["pca"] = np.zeros((4, 3), dtype=np.float32)
    return model, {"adata": data}


def _fixed_latent(model, data):
    method = ODEInference(
        model.module,
        model.inference_method.config,
        dims=model.dims,
        initial_distribution=model.inference_method.initial_distribution,
        latent=torch.zeros(1, 2),
    )
    return replace(model, inference_method=method), {}


@pytest.mark.parametrize(
    ("base", "adjust", "match"),
    [
        pytest.param("source", lambda m, d: (m, {}), "requires source observations", id="source_without_cells"),
        pytest.param("source", lambda m, d: (m, {"adata": d, "n_samples": 2}), "deterministic", id="draws_from_cells"),
        pytest.param("noise", lambda m, d: (_reconstructing(m), {}), "Custom reconstruction", id="reconstruct_nothing"),
        pytest.param(
            "noise",
            lambda m, d: (_reconstructing(m), {"adata": d, "n_samples": 2}),
            "Custom reconstruction",
            id="reconstruction_draws",
        ),
        pytest.param(
            "noise",
            lambda m, d: (_reconstructing(m), {"adata": d, "guidance": lambda vf, cells: vf}),
            "Custom reconstruction",
            id="reconstruction_guidance",
        ),
        pytest.param(
            "noise", lambda m, d: (_reconstructing(m, slice(1)), {"adata": d}), "Inference returned", id="output_shape"
        ),
        pytest.param("noise", _wider_input, "Expected 2 input features", id="input_width"),
        pytest.param("noise", _fixed_latent, "fixed latent", id="fixed_latent"),
        pytest.param(
            "conditional",
            lambda m, d: (_respec(m, conditions={**m.spec.data.conditions, "sample_idx": DOSE}), {"adata": d}),
            "overlap prediction metadata",
            id="reserved_condition_name",
        ),
        pytest.param(
            "conditional",
            lambda m, d: (
                _respec(m, conditions={"group": m.spec.data.conditions["drug"], "drug": DOSE}),
                {"adata": d, "conditions": {"drug": "A"}},
            ),
            "Ambiguous",
            id="ambiguous_condition",
        ),
        pytest.param(
            "conditional",
            lambda m, d: (
                _respec(m, d, conditions={**m.spec.data.conditions, "dose": TargetConditionConfig(A.X)}),
                {"adata": d[:, ::-1]},
            ),
            "feature order",
            id="condition_feature_order",
        ),
    ],
)
def test_rejects_invalid_models(base, adjust, match):
    model, kwargs = adjust(*_model(**BASES[base]))
    with pytest.raises(ValueError, match=match):
        model.predict(**kwargs)


def test_explicit_noise_requires_cell_derived_condition():
    model, data = _model(conditional=True)
    for settings in ({"drug": "A"}, {"dose": [1.0]}):
        assert model.predict(data, conditions=settings, n_samples=1).n_obs == data.n_obs
    with pytest.raises(ValueError, match="does not use input cells"):
        model.predict(data, conditions={"drug": "A", "dose": [1.0]})


def test_noise_field_without_encoder_cannot_use_cell_conditions():
    model, data = _model(conditional=True)
    prior = model.spec.model_copy(update={"module": NeuralVelocityConfig()}).build(data)
    with pytest.raises(ValueError, match="does not use input cells"):
        prior.predict(data)
