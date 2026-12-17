"""The sources' own continuous conditions (`source_continuous_conditions`): read from the source rows, carried with
each source cell through the matching, and into the condition encoder beside the targets' conditions."""

import anndata as ad
import lightning as pl
import numpy as np
import pytest
import torch
import yaml
from anndata.acc import A

from sckitflow import ModelConfig
from sckitflow._predict import predict_adata
from sckitflow.core.coupling import ExactCouplingConfig
from sckitflow.core.methods import CFMTrainingConfig, MatchedTrainingConfig, ODEInferenceConfig
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig
from sckitflow.core.nn.blocks import SetEncoderConfig
from sckitflow.data import DataManagerConfig, FlowDataModule
from sckitflow.data._group_encoders import LabelEncoderConfig
from sckitflow.dataset.sim import get_dummy_adata
from sckitflow.training import TrainingPlan

VOLTAGE = A.obsm["voltage"]


def _panels() -> tuple[ad.AnnData, ad.AnnData]:
    """Controls and perturbed cells, each in its own AnnData; a control's `voltage` is its first two state features,
    so every row can be checked against the state it travels with."""
    adata = get_dummy_adata(
        n_obs_pert=120,
        n_obs_ctrl=40,
        n_genes=6,
        obsm_keys_to_dim={},
        obs_columns_to_nunique_and_prefix={"drug": (3, "drug"), "cell_line": (2, "cell_line")},
        uns_keys_to_nunique_prefix_and_dim={"drug": (3, "drug", 4)},
        obs_columns_to_fixed_val={"drug": "control"},
        rng=np.random.default_rng(0),
    )
    adata.obs_names = adata.obs_names.astype(str)
    is_ctrl = (adata.obs["drug"] == "control").to_numpy()
    ctrl, pert = adata[is_ctrl].copy(), adata[~is_ctrl].copy()
    ctrl.obsm["voltage"] = np.asarray(ctrl.X[:, :2], dtype="float32")
    return ctrl, pert


def _data(**kwargs) -> DataManagerConfig:
    return DataManagerConfig(
        target_sample_rep=A.X,
        rep_lin=A.X,
        categorical_conditions={"drug": ("drug",)},
        categorical_reps={"drug": "drug"},
        control_values_dict={"drug": "control"},
        groups=("cell_line",),
        groups_encoding={"cell_line": LabelEncoderConfig(classes=("cell_line0", "cell_line1"))},
        **({"source_continuous_conditions": (VOLTAGE,)} | kwargs),
    )


def _spec() -> ModelConfig:
    encoder = MLPEncoderConfig(mlp=MLPConfig(hidden_dims=(8,)), output_dim=4)
    return ModelConfig(
        data=_data(),
        module=NeuralVelocityConfig(
            condition_encoder=SetEncoderConfig(
                output_dim=8,
                categorical_input_layers={"drug": encoder, "cell_line": encoder},
                continuous_input_layers={"voltage": encoder},
            )
        ),
        training=MatchedTrainingConfig(method=CFMTrainingConfig(), coupling=ExactCouplingConfig()),
        inference=ODEInferenceConfig(n_samples=1, n_steps=3),
    )


def test_the_covariate_rides_with_its_source_cell_through_the_matching():
    ctrl, pert = _panels()
    model = _spec().build([ctrl, pert])
    loader = FlowDataModule(model.manager, model.dims, [ctrl, pert], batch_size=16, n_train_steps=4).train_dataloader()
    generator = torch.Generator().manual_seed(0)
    for step_data in loader:
        matched, _ = model.training_method._matcher.match(step_data, generator=generator)
        for batch in (step_data, matched):
            torch.testing.assert_close(batch["source_condition_data"]["voltage"], batch["source_state"][:, :2])
        assert step_data["target_condition_data"] is None  # the targets have none of their own here


def test_training_and_prediction_read_it_from_the_sources():
    ctrl, pert = _panels()
    model = _spec().build([ctrl, pert])
    assert model.dims.condition_continuous_dims == {"voltage": 2}  # measured on the files holding sources
    # the condition encoder refuses a batch missing a configured covariate: training at all shows it arrives
    datamodule = FlowDataModule(model.manager, model.dims, [ctrl, pert], batch_size=8, n_train_steps=3)
    plan = TrainingPlan(model.training_method, torch.optim.Adam(model.module.parameters(), lr=1e-3))
    pl.Trainer(max_steps=3, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False).fit(
        plan, datamodule=datamodule
    )
    pred = predict_adata(model.manager, model.dims, model.inference_method, [ctrl, pert], max_per_group=4)
    assert np.isfinite(np.asarray(pred.X)).all()
    # each prediction carries its own source cell's covariate
    np.testing.assert_allclose(pred.obsm["voltage"], ctrl[pred.obs["source_obs_name"].to_numpy()].obsm["voltage"])


def test_only_the_files_holding_sources_need_it():
    ctrl, pert = _panels()
    assert VOLTAGE in _data().build().get_required_fields()
    del ctrl.obsm["voltage"]
    pert.obsm["voltage"] = np.zeros((pert.n_obs, 2), dtype="float32")  # on the targets, it is not read
    with pytest.raises(KeyError, match=r"AnnData 0 lacks A.obsm\['voltage'\] \(`source_continuous_conditions`\)"):
        _spec().build([ctrl, pert])


def test_a_key_on_both_sides_is_refused():
    with pytest.raises(ValueError, match=r"\['voltage'\] key both"):
        _data(continuous_conditions=(A.obsm["voltage"],))
    with pytest.raises(ValueError, match=r"\['voltage'\] name several"):
        _data(source_continuous_conditions=(VOLTAGE, A.layers["voltage"]))


def test_the_spec_round_trips_through_yaml():
    config = _data()
    spec = config.to_spec()
    assert spec["source_continuous_conditions"] == [["obsm", "voltage"]]
    assert DataManagerConfig.from_spec(yaml.safe_load(yaml.safe_dump(spec))) == config
