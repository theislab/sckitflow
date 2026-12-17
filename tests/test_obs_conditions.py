import anndata as ad
import lightning as pl
import numpy as np
import pytest
import torch
from anndata.acc import A

from sckitflow import ModelConfig
from sckitflow._predict import predict_adata
from sckitflow.core.coupling import ExactCouplingConfig
from sckitflow.core.methods import CFMTrainingConfig, MatchedTrainingConfig, Matcher, ODEInferenceConfig
from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig
from sckitflow.core.nn.blocks import SetEncoderConfig
from sckitflow.data import DataManagerConfig, FlowDataModule
from sckitflow.data._group_encoders import OneHotEncoderConfig
from sckitflow.dataset.sim import get_dummy_adata
from sckitflow.training import TrainingPlan

VOLTAGE = A.obsm["voltage"]
PANEL = OneHotEncoderConfig(categories=("v0", "v1"))


def _panels() -> tuple[ad.AnnData, ad.AnnData]:
    """Controls and perturbed cells, each in its own AnnData; a control's `voltage` is its first two state features,
    so every row can be checked against the state it travels with, and its `panel` alternates v0, v1."""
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
    ctrl.obs["panel"] = np.where(np.arange(ctrl.n_obs) % 2, "v1", "v0")
    return ctrl, pert


def _data(**kwargs) -> DataManagerConfig:
    defaults = {
        "target_sample_rep": A.X,
        "rep_lin": A.X,
        "group_by": ("cell_line", "drug"),
        "control": {"drug": "control"},
        "match_on": ("cell_line",),
        "group_conditions": {"drug": ("drug",)},
        "source_obs_conditions": {"voltage": VOLTAGE, "panel": A.obs["panel"]},
        "encodings": {"drug": "drug", "panel": PANEL},
    }
    return DataManagerConfig(**(defaults | kwargs))


def _spec() -> ModelConfig:
    encoder = MLPEncoderConfig(mlp=MLPConfig(hidden_dims=(8,)), output_dim=4)
    return ModelConfig(
        data=_data(),
        module=NeuralVelocityConfig(
            condition_encoder=SetEncoderConfig(
                output_dim=8,
                categorical_input_layers={"drug": encoder},
                continuous_input_layers={"voltage": encoder, "panel": encoder},
            )
        ),
        training=MatchedTrainingConfig(method=CFMTrainingConfig(), coupling=ExactCouplingConfig()),
        inference=ODEInferenceConfig(n_samples=1, n_steps=3),
    )


def test_source_conditions_ride_with_their_cell_through_the_matching():
    ctrl, pert = _panels()
    model = _spec().build([ctrl, pert])
    loader = FlowDataModule(model.manager, model.dims, [ctrl, pert], batch_size=16, n_train_steps=4).train_dataloader()
    matcher, generator = Matcher(model.spec.training.coupling.build()), torch.Generator().manual_seed(0)
    for step_data in loader:
        assert set(step_data["target_group_data"]) == {"drug"}  # cell_line only matches; it is not fed
        matched, _ = matcher.match(step_data, generator=generator)
        for batch in (step_data, matched):
            conditions = batch["source_condition_data"]
            torch.testing.assert_close(conditions["voltage"], batch["source_state"][:, :2])
            # the .obs column, one-hot per row: v1 where the row's voltage array came from an odd control
            assert set(map(tuple, conditions["panel"].tolist())) <= {(1.0, 0.0), (0.0, 1.0)}


def test_an_obs_column_is_encoded_per_row():
    ctrl, pert = _panels()
    model = _spec().build([ctrl, pert])
    assert model.dims.condition_continuous_dims == {"voltage": 2, "panel": 2}
    assert model.dims.condition_reps_dims == {"drug": 4}
    datamodule = FlowDataModule(model.manager, model.dims, [ctrl, pert], batch_size=8, n_train_steps=3)
    plan = TrainingPlan(model.training_method, torch.optim.Adam(model.module.parameters(), lr=1e-3))
    pl.Trainer(max_steps=3, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False).fit(
        plan, datamodule=datamodule
    )
    pred = predict_adata(model.manager, model.dims, model.inference_method, [ctrl, pert], max_per_group=4)
    source = ctrl[pred.obs["source_obs_name"].to_numpy()]
    np.testing.assert_allclose(pred.obsm["voltage"], source.obsm["voltage"])
    np.testing.assert_array_equal(pred.obsm["panel"][:, 1] == 1, source.obs["panel"].to_numpy() == "v1")


def test_two_names_may_read_one_array():
    ctrl, pert = _panels()
    data = _data(source_obs_conditions={"voltage": VOLTAGE, "again": VOLTAGE}, encodings={"drug": "drug"})
    assert data.build().get_data_dimensionalities([ctrl, pert]).condition_continuous_dims == {"voltage": 2, "again": 2}


def test_they_are_required_fields():
    fields = _data().build().get_required_fields()
    assert VOLTAGE in fields and A.obs["panel"] in fields and A.uns["drug"] in fields


def test_the_files_holding_sources_must_have_them():
    ctrl, pert = _panels()
    del ctrl.obsm["voltage"]
    pert.obsm["voltage"] = np.zeros((pert.n_obs, 2), dtype="float32")  # on the targets, it is not read
    with pytest.raises(KeyError, match=r"AnnData 0 lacks A.obsm\['voltage'\] \(`source_obs_conditions\['voltage'\]`\)"):
        _spec().build([ctrl, pert])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"group_conditions": {"drug": ("dose",)}}, r"`group_conditions` reads \['dose'\]"),
        ({"control": {"dose": "0"}}, r"`control` reads \['dose'\]"),
        ({"match_on": ("dose",)}, r"`match_on` reads \['dose'\]"),
        ({"target_obs_conditions": {"drug": A.obsm["x"]}}, r"\['drug'\] name several conditions"),
        ({"encodings": {"drug": "drug"}}, r"\['panel'\] need an `encodings` entry"),
        ({"encodings": {"drug": "drug", "panel": PANEL, "voltage": PANEL}}, r"`encodings` \['voltage'\] encode no"),
        ({"pairs": ((("a",), ("b",)),)}, "tuples of `group_by` values"),
    ],
)
def test_inconsistent_configs_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        _data(**change)


def test_unpaired_prediction_has_no_sources_to_read_them_from():
    ctrl, pert = _panels()
    model = _spec().build([ctrl, pert])
    with pytest.raises(ValueError, match="Unpaired prediction.*source_obs_conditions"):
        predict_adata(model.manager, model.dims, model.inference_method, [ctrl, pert], control={})


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        (np.linspace(600, 650, 40), TypeError, r"A.obs\['panel'\], which holds floats"),
        (np.where(np.arange(40) % 2, "v1", None), ValueError, "has missing values"),
        (np.where(np.arange(40) % 2, "v1", "v2"), ValueError, r"cannot encode A.obs\['panel'\].*v2"),
    ],
)
def test_an_obs_column_condition_is_a_complete_categorical(values, error, message):
    ctrl, pert = _panels()
    ctrl.obs["panel"] = values
    with pytest.raises(error, match=rf"`source_obs_conditions\['panel'\]`.*{message}"):
        _spec().build([ctrl, pert])
