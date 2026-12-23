"""The sources' own state rep (`source_sample_rep`): GENOT-style training from it, matched by Gromov-Wasserstein."""

import logging

import anndata as ad
import lightning as pl
import numpy as np
import pandas as pd
import pytest
import torch
from anndata.acc import A

from sckitflow import Model, ModelConfig
from sckitflow._predict import predict_adata
from sckitflow.core.coupling import GromovWassersteinCouplingConfig
from sckitflow.core.methods import (
    CFMTrainingConfig,
    FlowConfig,
    MatchedTrainingConfig,
    ODEInference,
    ODEInferenceConfig,
)
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig, SetEncoderConfig
from sckitflow.core.probability_paths import AffinePathConfig, NoiseStartConfig, SourceStartConfig
from sckitflow.data import DataManagerConfig, FlowDataModule, GroupConditionConfig
from sckitflow.data._group_encoders import LabelEncoderConfig
from sckitflow.dataset.sim import get_dummy_adata
from sckitflow.training import TrainingPlan

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]
LAYER = MLPEncoderConfig(mlp=MLPConfig(hidden_dims=(8,)), output_dim=8)
ENCODER = {
    "condition_encoder": SetEncoderConfig(output_dim=8, categorical_input_layers={"drug": LAYER, "cell_line": LAYER}),
    "source_encoder": LAYER,
}


def _two_spaces(source_width: int = 4):
    """Controls whose state is `X_atac`, perturbed cells whose state is `X_rna` (6 wide); each file only has its own."""
    adata = get_dummy_adata(
        n_obs_pert=120,
        n_obs_ctrl=40,
        n_genes=10,
        obsm_keys_to_dim={},
        obs_columns_to_nunique_and_prefix={"drug": (3, "drug"), "cell_line": (2, "cell_line")},
        uns_keys_to_nunique_prefix_and_dim={"drug": (3, "drug", 4)},
        obs_columns_to_fixed_val={"drug": "control"},
        rng=np.random.default_rng(0),
    )
    adata.obs_names = adata.obs_names.astype(str)
    rng = np.random.default_rng(1)
    is_ctrl = (adata.obs["drug"] == "control").to_numpy()
    ctrl, pert = adata[is_ctrl].copy(), adata[~is_ctrl].copy()
    ctrl.obsm["X_atac"] = rng.normal(size=(ctrl.n_obs, source_width)).astype("float32")
    pert.obsm["X_rna"] = rng.normal(size=(pert.n_obs, 6)).astype("float32")
    return ctrl, pert


def _spec(*, module: dict | None = None) -> ModelConfig:
    return ModelConfig(
        data=DataManagerConfig(
            target_sample_rep=A.obsm["X_rna"],
            source_sample_rep=A.obsm["X_atac"],
            target_group_by=("cell_line", "drug"),
            source={"drug": "control"},
            match_on=("cell_line",),
            conditions={
                "cell_line": GroupConditionConfig(
                    columns=("cell_line",), encoding=LabelEncoderConfig(classes=("cell_line0", "cell_line1"))
                ),
                "drug": GroupConditionConfig(columns=("drug",), encoding="drug"),
            },
            source_rep_quad=A.obsm["X_atac"],
            target_rep_quad=A.obsm["X_rna"],
        ),
        module=NeuralVelocityConfig(**(ENCODER if module is None else module)),
        flow=FlowConfig(source_role="condition", path=AffinePathConfig(start=NoiseStartConfig())),
        training=MatchedTrainingConfig(
            method=CFMTrainingConfig(),
            # scaled costs: unscaled float32 squared distances make entropic GW underflow to a degenerate plan
            coupling=GromovWassersteinCouplingConfig(scale_cost="mean", epsilon=0.1, inner_stop_thr=1e-5),
        ),
        inference=ODEInferenceConfig(n_samples=1, n_steps=3),
    )


def test_generating_from_the_sources_own_rep(tmp_path, caplog):
    ctrl, pert = _two_spaces()
    model = _spec().build([ctrl, pert])
    assert (model.dims.state_dim, model.dims.source_state_dim) == (6, 4)
    datamodule = FlowDataModule(model.manager, model.dims, [ctrl, pert], batch_size=8, n_train_steps=3)
    plan = TrainingPlan(model.training_method, torch.optim.Adam(model.module.parameters(), lr=1e-3))
    with caplog.at_level(logging.WARNING):
        pl.Trainer(
            max_steps=3, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False
        ).fit(plan, datamodule=datamodule)
    assert "uniform coupling" not in caplog.text  # the GW plan was real, not the uniform fallback

    model.save_pretrained(tmp_path)
    loaded = Model.from_pretrained(tmp_path, [ctrl, pert])
    for key, weight in model.module.state_dict().items():
        assert loaded.module.state_dict()[key].equal(weight)
    pred = predict_adata(loaded.manager, loaded.dims, loaded.inference_method, [ctrl, pert], max_per_group=4)
    assert pred.n_vars == 6 and np.isfinite(np.asarray(pred.X)).all()  # predictions live in the targets' space


@pytest.mark.parametrize("aggregate", ["samples", "mean"])
def test_predictions_name_their_source_cells(aggregate):
    """Each prediction names the control cell it was conditioned on: its cell line's controls in obs order, tiled."""
    ctrl, pert = _two_spaces()
    model = _spec().build([ctrl, pert])
    inference = ODEInference(
        model.module,
        ODEInferenceConfig(n_samples=2),
        dims=model.dims,
        initial_distribution=model.inference_method.initial_distribution,
    )
    pred = predict_adata(model.manager, model.dims, inference, [ctrl, pert], max_per_group=15, aggregate=aggregate)

    first = pred.obs if aggregate == "mean" else pred.obs[pred.obs["sample_idx"] == 0]
    assert len(first) == len(pred.obs) // (1 if aggregate == "mean" else 2)
    for (cell_line, _), obs in first.groupby(["cell_line", "drug"], observed=True):
        controls = ctrl.obs_names[ctrl.obs["cell_line"] == cell_line][:15]
        assert list(obs["source_obs_name"]) == [controls[i % len(controls)] for i in range(len(obs))]
    assert list(pred.var_names) == [f"X_rna_{i}" for i in range(6)]


def test_two_spaces_of_the_same_width_are_told_apart():
    ctrl, pert = _two_spaces(source_width=6)  # ATAC and RNA both 6 wide: only `source_sample_rep` tells them apart
    assert _spec().build([ctrl, pert]).dims.source_state_dim == 6
    with pytest.raises(ValueError, match="source_encoder"):
        _spec().model_copy(
            update={"flow": FlowConfig(source_role="start", path=AffinePathConfig(start=SourceStartConfig()))}
        ).build([ctrl, pert])


def test_inference_alone_refuses_to_start_from_another_space():
    ctrl, pert = _two_spaces()
    model = _spec().build([ctrl, pert])
    with pytest.raises(ValueError, match="same state representation"):
        ODEInference(
            torch.nn.Linear(1, 1),
            dims=model.dims,
            initial_distribution=SourceStartConfig().build(),
        )


def test_source_encoder_reads_the_other_space():
    """The sources have their own width, so only a source encoder can read them.

    Its input width always comes from the data: ``MLPEncoderConfig`` has no ``input_dim`` to get wrong.
    """
    ctrl, pert = _two_spaces()
    model = _spec().build([ctrl, pert])
    assert model.inference_method.requires_source
    unread = SetEncoderConfig(output_dim=8, categorical_input_layers={"drug": LAYER, "cell_line": LAYER})
    for module in ({}, {"condition_encoder": unread}):
        with pytest.raises(ValueError, match="source encoder"):
            _spec(module=module).build([ctrl, pert])


def test_reloading_needs_target_cells(tmp_path):
    ctrl, pert = _two_spaces()
    _spec().build([ctrl, pert]).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="None of the AnnData holds target cells"):
        Model.from_pretrained(tmp_path, ctrl)


def test_each_side_has_its_own_width_under_one_key():
    """The same obsm keys, holding a different width per side: state and quadratic term per side, a shared linear term."""
    n, d0, d1, shared, b = 100, 23, 28, 14, 8
    rng = np.random.default_rng(0)
    x0, x1 = rng.normal(size=(n, d0)), rng.normal(size=(n, d1))
    uns = {"source": {"control": np.array([1, 0]), "target": np.array([0, 1])}}
    adata0 = ad.AnnData(
        X=x0, obs={"source": "control"}, obsm={"X_rep": x0, "X_lin": x0[:, :shared], "X_quad": x0[:, shared:]}, uns=uns
    )
    adata1 = ad.AnnData(
        X=x1, obs={"source": "target"}, obsm={"X_rep": x1, "X_lin": x1[:, :shared], "X_quad": x1[:, shared:]}, uns=uns
    )
    dm = DataManagerConfig(
        target_group_by=("source",),
        source={"source": "control"},
        conditions={"source": GroupConditionConfig(columns=("source",), encoding="source")},
        target_sample_rep=A.obsm["X_rep"],
        source_sample_rep=A.obsm["X_rep"],
        rep_lin=A.obsm["X_lin"],
        source_rep_quad=A.obsm["X_quad"],
        target_rep_quad=A.obsm["X_quad"],
    ).build()

    step_data = next(iter(dm.get_dataloaders([adata0, adata1], batch_size=b)["train"]))
    assert step_data["source_state"].shape == (b, d0)
    assert step_data["target_state"].shape == (b, d1)
    assert step_data["source_coupling_lin"].shape == (b, shared)
    assert step_data["target_coupling_lin"].shape == (b, shared)
    assert step_data["source_coupling_quad"].shape == (b, d0 - shared)
    assert step_data["target_coupling_quad"].shape == (b, d1 - shared)

    dims = dm.get_data_dimensionalities([adata0, adata1])  # and a model can be built on it
    assert (dims.state_dim, dims.source_state_dim) == (d1, d0)
    assert (dims.source_quad_dim, dims.target_quad_dim, dims.source_lin_dim) == (d0 - shared, d1 - shared, shared)


@pytest.mark.parametrize("device", DEVICES)
def test_direct_prediction_crosses_spaces(device):
    ctrl, pert = _two_spaces()
    model = _spec().build([ctrl, pert])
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
    with pytest.raises(ValueError, match="requires source observations"):
        model.predict()


def test_separate_source_layer_checks_input_marker_order():
    ctrl, pert = _two_spaces()
    spec = _spec()
    data = spec.data.model_copy(update={"source_sample_rep": A.X})
    model = spec.model_copy(update={"data": data}).build([ctrl, pert])
    cells = ctrl[:2].copy()
    cells.obs["drug"] = pert.obs["drug"].iloc[0]
    assert model.predict(cells).shape == (2, 6)
    with pytest.raises(ValueError, match="feature order"):
        model.predict(cells[:, ::-1])
