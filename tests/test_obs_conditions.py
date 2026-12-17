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
from sckitflow.data import (
    DataManagerConfig,
    FlowDataModule,
    GroupConditionConfig,
    SourceConditionConfig,
    TargetConditionConfig,
)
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
        "conditions": {
            "drug": GroupConditionConfig(columns=("drug",), encoding="drug"),
            "voltage": SourceConditionConfig(VOLTAGE),
            "panel": SourceConditionConfig(A.obs["panel"], encoding=PANEL),
        },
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
    loader = FlowDataModule(
        model.manager, model.dims, [ctrl, pert], batch_size=16, n_train_steps=4, loader_kwargs={"return_index": True}
    ).train_dataloader()
    matcher, generator = Matcher(model.spec.training.coupling.build()), torch.Generator().manual_seed(0)
    for step_data in loader:
        assert set(step_data["target_group_data"]) == {"drug"}  # cell_line only matches; it is not fed
        matched, _ = matcher.match(step_data, generator=generator)
        for batch in (step_data, matched):
            conditions = batch["source_condition_data"]
            torch.testing.assert_close(conditions["voltage"], batch["source_state"][:, :2])
            # the .obs column: each row's one-hot is its own source cell's panel
            panel = ctrl.obs["panel"].to_numpy()[batch["source_row"].numpy()]
            np.testing.assert_array_equal(conditions["panel"][:, 1].numpy() == 1, panel == "v1")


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
    data = _data(conditions={"voltage": SourceConditionConfig(VOLTAGE), "again": SourceConditionConfig(VOLTAGE)})
    assert data.build().get_data_dimensionalities([ctrl, pert]).condition_continuous_dims == {"voltage": 2, "again": 2}


def test_an_obs_column_may_be_encoded_by_a_table():
    ctrl, pert = _panels()
    ctrl.uns["panel"] = {"v0": np.array([1.0, 2.0, 3.0]), "v1": np.array([4.0, 5.0, 6.0])}
    data = _data(conditions={**_data().conditions, "panel": SourceConditionConfig(A.obs["panel"], encoding="panel")})
    parts = data.build()._selection([ctrl, pert]).adatas
    encoded = parts[0].obsm["_sckitflow_panel"]
    assert encoded.dtype == np.float32
    np.testing.assert_array_equal(encoded[:, 0], np.where(ctrl.obs["panel"] == "v1", 4.0, 1.0))


def test_a_target_obs_column_is_read_only_where_the_targets_are():
    ctrl, pert = _panels()
    pert.obs["plate"] = np.where(np.arange(pert.n_obs) % 3, "p1", "p0")
    ctrl.obs["plate"] = None  # the controls' plate is not read: only the targets' cells carry this condition
    plates = OneHotEncoderConfig(categories=("p0", "p1"))
    data = _data(conditions={**_data().conditions, "plate": TargetConditionConfig(A.obs["plate"], encoding=plates)})
    dims = data.build().get_data_dimensionalities([ctrl, pert])
    assert dims.condition_continuous_dims == {"plate": 2, "voltage": 2, "panel": 2}


def test_a_missing_obs_column_is_named():
    ctrl, pert = _panels()
    del ctrl.obs["panel"]
    with pytest.raises(KeyError, match=r"AnnData 0 lacks A.obs\['panel'\] \(`conditions\['panel'\]`\)"):
        _spec().build([ctrl, pert])


def test_they_are_required_fields():
    fields = _data().build().get_required_fields()
    assert VOLTAGE in fields and A.obs["panel"] in fields and A.uns["drug"] in fields


def test_the_files_holding_sources_must_have_them():
    ctrl, pert = _panels()
    del ctrl.obsm["voltage"]
    pert.obsm["voltage"] = np.zeros((pert.n_obs, 2), dtype="float32")  # on the targets, it is not read
    with pytest.raises(KeyError, match=r"AnnData 0 lacks A.obsm\['voltage'\] \(`conditions\['voltage'\]`\)"):
        _spec().build([ctrl, pert])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"conditions": {"drug": GroupConditionConfig(columns=("dose",), encoding="drug")}},
            r"`conditions` reads \['dose'\]",
        ),
        ({"control": {"dose": "0"}}, r"`control` reads \['dose'\]"),
        ({"match_on": ("dose",)}, r"`match_on` reads \['dose'\]"),
        (
            {
                "conditions": {
                    "a": GroupConditionConfig(columns=("drug",), encoding="drug"),
                    "b": GroupConditionConfig(columns=("drug",), encoding="drug"),
                }
            },
            "several group conditions",
        ),
        ({"pairs": ((("a",), ("b",)),)}, "tuples of `group_by` values"),
    ],
)
def test_inconsistent_configs_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        _data(**change)


def test_unpaired_prediction_has_no_sources_to_read_them_from():
    ctrl, pert = _panels()
    model = _spec().build([ctrl, pert])
    with pytest.raises(ValueError, match="Unpaired prediction.*SourceConditionConfig"):
        predict_adata(model.manager, model.dims, model.inference_method, [ctrl, pert], control={})
    with pytest.raises(ValueError, match="Unpaired prediction.*SourceConditionConfig"):
        model.manager.get_eval_loader([ctrl, pert], control={})


def test_pairs_still_give_sources_without_control():
    ctrl, pert = _panels()
    model = _spec().build([ctrl, pert])
    pairs = {("cell_line0", "control"): ("cell_line0", "drug1")}
    step_data, _ = next(iter(model.manager.get_eval_loader([ctrl, pert], control={}, pairs=pairs)))
    assert set(step_data["source_condition_data"]) == {"voltage", "panel"}


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        (np.linspace(600, 650, 40), TypeError, r"A.obs\['panel'\], which holds floats"),
        (np.where(np.arange(40) % 2, "v1", None), ValueError, "has missing values"),
        (np.where(np.arange(40) % 2, "v1", "v2"), ValueError, r"A.obs\['panel'\], which it cannot encode.*v2"),
    ],
)
def test_an_obs_column_condition_is_a_complete_categorical(values, error, message):
    ctrl, pert = _panels()
    ctrl.obs["panel"] = values
    with pytest.raises(error, match=rf"`conditions\['panel'\]`.*{message}"):
        _spec().build([ctrl, pert])


def test_repeated_pair_source_is_rejected():
    source = ("cell_line0", "control")
    with pytest.raises(ValueError, match="source.*more than one"):
        _data(pairs=((source, ("cell_line0", "drug1")), (source, ("cell_line0", "drug2"))))


@pytest.mark.parametrize("table", [False, True])
def test_obs_conditions_only_read_their_own_rows(table):
    ctrl, pert = _panels()
    pert.obs["panel"] = "target-only"
    pert.obs["plate"] = "v1"
    ctrl.obs["plate"] = None
    data = _data(
        conditions={
            "panel": SourceConditionConfig(A.obs["panel"], encoding="panels" if table else PANEL),
            "plate": TargetConditionConfig(A.obs["plate"], encoding=PANEL),
        },
    ).build()
    ctrl.uns["panels"] = {"v0": np.array([1, 0]), "v1": np.array([0, 1])}
    data.get_data_dimensionalities([ctrl, pert])
    mixed = ad.concat([ctrl, pert], uns_merge="first")
    mixed = mixed[np.random.default_rng(0).permutation(mixed.n_obs)].copy()
    part = data._selection(mixed).adatas[0]
    source = mixed.obs["drug"].to_numpy() == "control"
    np.testing.assert_array_equal(
        part.obsm["_sckitflow_panel"][source, 1], mixed.obs["panel"].to_numpy()[source] == "v1"
    )
    np.testing.assert_array_equal(part.obsm["_sckitflow_plate"][~source, 1], 1)


def test_pair_override_only_encodes_selected_source_rows():
    ctrl, pert = _panels()
    ctrl.obs.loc[ctrl.obs["cell_line"] != "cell_line0", "panel"] = "unused"
    pairs = {("cell_line0", "control"): ("cell_line0", "drug1")}
    loader = _data().build().get_eval_loader([ctrl, pert], control={}, pairs=pairs)
    batch, _ = next(iter(loader))
    assert batch["source_condition_data"]["panel"].shape[1] == 2


@pytest.mark.parametrize("cls", [SourceConditionConfig, TargetConditionConfig])
def test_obs_encoding_is_required_only_for_columns(cls):
    with pytest.raises(ValueError, match="requires an encoding"):
        cls(A.obs["panel"])
    with pytest.raises(ValueError, match="cannot have an encoding"):
        cls(VOLTAGE, encoding=PANEL)


def test_conditions_namespace_and_spec_round_trip():
    from sckitflow.data import conditions

    assert conditions.SourceConditionConfig is SourceConditionConfig
    assert conditions.TargetConditionConfig is TargetConditionConfig
    assert conditions.GroupConditionConfig is GroupConditionConfig
    config = _data(conditions={**_data().conditions, "dose": conditions.TargetConditionConfig(A.obsm["dose"])})
    spec = config.to_spec()
    assert {name: c["type"] for name, c in spec["conditions"].items()} == {
        "drug": "sckitflow.condition.group",
        "voltage": "sckitflow.condition.source",
        "panel": "sckitflow.condition.source",
        "dose": "sckitflow.condition.target",
    }
    assert DataManagerConfig.from_spec(spec) == config


@pytest.mark.parametrize("operation", ["get_data_dimensionalities", "get_eval_loader", "get_dataloaders"])
def test_missing_source_cells_fail_before_reading_conditions(operation):
    _, pert = _panels()
    with pytest.raises(ValueError, match="no source cells.*SourceConditionConfig"):
        getattr(_data().build(), operation)(pert)


def test_generated_condition_never_shadows_source_state():
    ctrl, pert = _panels()
    ctrl.obsm["_sckitflow_panel"] = np.full((ctrl.n_obs, 3), 42.0)
    dm = _data(source_sample_rep=A.obsm["_sckitflow_panel"]).build()
    with pytest.raises(ValueError, match="_sckitflow_panel.*conditions"):
        dm.get_data_dimensionalities([ctrl, pert])
    np.testing.assert_array_equal(ctrl.obsm["_sckitflow_panel"], 42.0)


@pytest.mark.parametrize("explicit", [False, True], ids=["match_on", "many_to_one_pairs"])
def test_grouping_by_voltage_selects_sources_without_conditioning(explicit):
    import pandas as pd

    obs = pd.DataFrame(
        {
            "cell_line": "A549",
            "drug": ["control"] * 128 + ["aspirin"] * 128,
            "voltage": ["v0"] * 64 + ["v1"] * 64 + ["target_panel"] * 128,
        },
        index=np.arange(256).astype(str),
    )
    adata = ad.AnnData(np.arange(256, dtype=np.float32)[:, None], obs=obs)
    target = ("A549", "aspirin", "target_panel")
    pairs = {("A549", "control", voltage): target for voltage in ("v0", "v1")}
    sampling = (
        {"pairs": tuple(pairs.items())} if explicit else {"control": {"drug": "control"}, "match_on": ("cell_line",)}
    )
    config = DataManagerConfig(target_sample_rep=A.X, group_by=("cell_line", "drug", "voltage"), **sampling)
    dm = DataManagerConfig.from_spec(config.to_spec()).build()
    loader = dm.get_dataloaders(adata, batch_size=16, seed=8)["train"]
    seen = set()
    for _, batch in zip(range(32), loader, strict=False):
        assert batch["target_group_data"] is None
        assert batch["source_condition_data"] is None
        assert batch["target_condition_data"] is None
        voltage = torch.unique(batch["source_state"][:, 0] // 64)
        assert len(voltage) == 1
        seen.add(voltage.item())
    assert seen == {0, 1}

    for override in (None, pairs):
        [(batch, leaf)] = dm.get_eval_loader(adata, pairs=override)
        assert leaf == target
        assert set(batch["source_state"][:, 0].tolist()) == set(range(128))
