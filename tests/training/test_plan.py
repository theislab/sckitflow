import copy
import warnings

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch
import torchmetrics
from anndata import AnnData
from anndata.acc import A

from sckitflow._predict import predict_adata
from sckitflow.core._types import PredictionData
from sckitflow.core.methods import CFMTraining, ODEInference, ODEInferenceConfig
from sckitflow.core.nn import MLPConfig, NeuralVelocity, NeuralVelocityConfig
from sckitflow.core.nn.blocks._time_features import TorchCFMTimeFeaturesConfig
from sckitflow.data import DataManagerConfig, FlowDataModule
from sckitflow.data._dims import DataDimensions
from sckitflow.data._group_encoders import OneHotEncoderConfig
from sckitflow.training import TrainingPlan

DRUGS = ("control", "a", "b", "c")
GROUPS = {"groups": ("cell_line",), "groups_encoding": {"cell_line": OneHotEncoderConfig(categories=("c1", "c2"))}}


def _adata() -> AnnData:
    """Two cell lines by four drugs, five cells each; drug `b` is `val1`, `c` is `val2`."""
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({"cell_line": np.repeat(["c1", "c2"], 20), "drug": np.tile(np.repeat(DRUGS, 5), 2)})
    obs["split"] = obs["drug"].map({"control": "train", "a": "train", "b": "val1", "c": "val2"})
    adata = AnnData(rng.standard_normal((len(obs), 2)).astype(np.float32), obs=obs.astype("category"))
    adata.var_names = ["g0", "g1"]
    adata.uns["drug"] = {d: rng.standard_normal(3).astype(np.float32) for d in DRUGS}
    return adata


def _dims() -> DataDimensions:
    """Shape spec matching the test module: an unconditional `NeuralVelocity` on 2D data.

    Only `state_dim` is read by the code under test; the covariate fields are
    populated with the same values the datamodule's manager produces, so a
    future test that reads them sees a consistent picture.
    """
    return DataDimensions(
        state_dim=2,
        feature_names=pd.Index(["g0", "g1"]),
        condition_reps_dims={"drug": 3},
        condition_continuous_dims=None,
        response_reps_dims=None,
        response_continuous_dims=None,
        groups_reps_dims={"cell_line": 2},
        source_lin_dim=None,
        source_quad_dim=None,
        target_lin_dim=None,
        target_quad_dim=None,
    )


@pytest.fixture
def dims() -> DataDimensions:
    return _dims()


def _datamodule(adata: AnnData, **dm_kwargs) -> FlowDataModule:
    dm = DataManagerConfig(
        target_sample_rep=A.X,
        categorical_conditions={"drug": ("drug",)},
        categorical_reps={"drug": "drug"},
        **dm_kwargs,
    ).build()
    return FlowDataModule.from_adata(adata, dm, n_train_steps=10, batch_size=8)


def _module() -> NeuralVelocity:
    return NeuralVelocityConfig(
        time_features=TorchCFMTimeFeaturesConfig(n_time_features=16, max_period=1_000),
        field_decoder=MLPConfig(hidden_dims=(8,)),
    ).build(_dims())


def _trainer(max_steps: int = 3, **kwargs) -> pl.Trainer:
    return pl.Trainer(
        max_steps=max_steps,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **kwargs,
    )


def _inference(module: torch.nn.Module, dims: DataDimensions) -> ODEInference:
    return ODEInference(module, ODEInferenceConfig(n_steps=2), dims=dims)


def _fit(module: torch.nn.Module, dims: DataDimensions, seed: int) -> dict[str, torch.Tensor]:
    plan = TrainingPlan(
        CFMTraining(module, dims=dims),
        torch.optim.SGD(module.parameters(), lr=0.1),
        seed=seed,
    )
    _trainer(limit_val_batches=0).fit(plan, datamodule=_datamodule(_adata(), split_by="split"))
    return {k: v.clone() for k, v in module.state_dict().items()}


def test_fit_logs_loss_and_updates_weights(dims):
    module = _module()
    before = copy.deepcopy(module.state_dict())
    plan = TrainingPlan(CFMTraining(module, dims=dims), torch.optim.SGD(module.parameters(), lr=0.1))
    trainer = _trainer(limit_val_batches=0)
    trainer.fit(plan, datamodule=_datamodule(_adata(), split_by="split"))

    assert trainer.global_step == 3
    assert torch.isfinite(trainer.callback_metrics["loss"])
    assert any(not before[k].equal(v) for k, v in module.state_dict().items())


def _validate(val_names: tuple[str, ...], dims: DataDimensions) -> dict[str, torch.Tensor]:
    module = _module()
    plan = TrainingPlan(
        CFMTraining(module, dims=dims),
        torch.optim.SGD(module.parameters(), lr=0.1),
        inference_method=_inference(module, dims),
        metrics={"mse": torchmetrics.MeanSquaredError()},
        val_names=val_names,
    )
    dmod = _datamodule(_adata(), split_by="split")
    trainer = _trainer(max_steps=2, val_check_interval=2, check_val_every_n_epoch=None, num_sanity_val_steps=0)
    trainer.fit(plan, datamodule=dmod)
    return trainer.callback_metrics


def test_validation_logs_metrics(dims):
    metrics = _validate(("val1", "val2"), dims)
    assert torch.isfinite(metrics["val1/mse"])


def test_validation_logs_one_metric_per_val_name(dims):
    metrics = _validate(("val1", "val2"), dims)
    assert {"val1/mse", "val2/mse"} <= set(metrics)


def test_validation_without_inference_logs_nothing(dims):
    module = _module()
    plan = TrainingPlan(
        CFMTraining(module, dims=dims),
        torch.optim.SGD(module.parameters()),
        metrics={"mse": torchmetrics.MeanSquaredError()},
    )
    trainer = _trainer(max_steps=2, val_check_interval=2, check_val_every_n_epoch=None, num_sanity_val_steps=0)
    trainer.fit(plan, datamodule=_datamodule(_adata(), split_by="split"))
    assert not any("/" in k for k in trainer.callback_metrics)


def test_configure_optimizers(dims):
    module = _module()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    assert TrainingPlan(CFMTraining(module, dims=dims), optimizer).configure_optimizers() is optimizer

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    config = TrainingPlan(
        CFMTraining(module, dims=dims), optimizer, lr_scheduler=scheduler, lr_scheduler_interval="epoch"
    ).configure_optimizers()
    assert config == {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

    with pytest.raises(ValueError, match="without an optimizer"):
        TrainingPlan(CFMTraining(module, dims=dims)).configure_optimizers()


def test_same_seed_same_weights(dims):
    module = _module()
    first = _fit(copy.deepcopy(module), dims, seed=1)
    same = _fit(copy.deepcopy(module), dims, seed=1)
    other = _fit(copy.deepcopy(module), dims, seed=2)
    assert all(first[k].equal(same[k]) for k in first)
    assert any(not first[k].equal(other[k]) for k in first)


@pytest.fixture
def paired(dims):
    """A datamodule with `control` registered as the drug's control value."""
    adata = _adata()
    return _datamodule(adata, **GROUPS, control_values_dict={"drug": "control"}), adata


def test_predict_adata_unconditional():
    """No groups or conditions: one group of every cell, generated from noise, one row per sample."""
    adata = AnnData(np.random.default_rng(0).standard_normal((20, 2)).astype(np.float32))
    dmod = FlowDataModule.from_adata(adata, DataManagerConfig(target_sample_rep=A.X).build(), batch_size=8)
    inference = ODEInference(
        _module(), ODEInferenceConfig(generate_from_noise=True, n_samples=10, n_steps=2), dims=dmod.data_dims
    )
    pred = predict_adata(dmod.dm, dmod.data_dims, inference, adata)
    assert pred.n_obs == 10 and pred.n_vars == 2
    assert "source_obs_name" not in pred.obs


def test_predict_adata_schema(paired, dims):
    dmod, adata = paired
    pred = predict_adata(dmod.dm, dmod.data_dims, _inference(_module(), dims), adata)
    assert isinstance(pred, AnnData)
    assert list(pred.var_names) == list(dmod.data_dims.feature_names) == ["g0", "g1"]
    assert {"cell_line", "drug"} <= set(pred.obs.columns)
    assert set(pred.obs["drug"]) == {"a", "b", "c"}
    assert pred.n_obs == 30


def test_predict_adata_return_raw(paired, dims):
    dmod, adata = paired
    pred, raw = predict_adata(dmod.dm, dmod.data_dims, _inference(_module(), dims), adata, return_raw=True)
    assert isinstance(raw, PredictionData)
    np.testing.assert_array_equal(np.asarray(raw.X), pred.X)


def test_predict_adata_max_per_group(paired, dims):
    dmod, adata = paired
    pred = predict_adata(dmod.dm, dmod.data_dims, _inference(_module(), dims), adata, max_per_group=2)
    assert pred.obs.value_counts(["cell_line", "drug"]).max() <= 2
    assert pred.n_obs == 2 * 6


@pytest.mark.parametrize(
    ("registered", "control_values_dict", "expected_drugs"),
    [
        ({"drug": "control"}, None, {"a", "b", "c"}),
        ({"drug": "control"}, {}, set(DRUGS)),
        (None, {"drug": "control"}, {"a", "b", "c"}),
        (None, {"drug": "nonexistent"}, set(DRUGS)),
    ],
)
def test_predict_adata_control_values(registered, control_values_dict, expected_drugs, dims):
    adata = _adata()
    dmod = _datamodule(adata, **GROUPS, control_values_dict=registered)
    pred = predict_adata(
        dmod.dm, dmod.data_dims, _inference(_module(), dims), adata, control_values_dict=control_values_dict
    )
    assert set(pred.obs["drug"]) == expected_drugs


@pytest.mark.parametrize("training", [True, False])
def test_predict_adata_restores_mode(paired, training, dims):
    dmod, adata = paired
    module = _module().train(training)
    predict_adata(dmod.dm, dmod.data_dims, _inference(module, dims), adata)
    assert module.training is training


def test_checkpoint_restores_datamodule(tmp_path, dims):
    adata = _adata()
    dmod = _datamodule(adata, split_by="split")
    module = _module()
    trainer = _trainer(max_steps=1, limit_val_batches=0)
    trainer.fit(TrainingPlan(CFMTraining(module, dims=dims), torch.optim.SGD(module.parameters())), datamodule=dmod)
    path = tmp_path / "run.ckpt"
    trainer.save_checkpoint(path)

    restored = FlowDataModule.load_from_checkpoint(str(path), adata)
    assert restored.dm.config == dmod.dm.config
    assert restored.data_dims.feature_names.equals(dmod.data_dims.feature_names)
    assert restored.adata is adata
    assert restored.val_names == dmod.val_names


def _train_keys(dims: DataDimensions, seed: int = 0, **trainer_kwargs) -> list[int]:
    """The torch seed of every training micro-batch."""
    module = _module()
    method = CFMTraining(module, dims=dims)
    keys = []
    compute_loss = method.compute_loss

    def spy(batch, *, generator):
        keys.append(generator.initial_seed())
        return compute_loss(batch, generator=generator)

    method.compute_loss = spy
    plan = TrainingPlan(method, torch.optim.SGD(module.parameters(), lr=0.1), seed=seed)
    _trainer(max_steps=2, limit_val_batches=0, **trainer_kwargs).fit(
        plan, datamodule=_datamodule(_adata(), split_by="split")
    )
    return keys


@pytest.mark.parametrize("fallback", [0.0, 1.0])
def test_fallbacks_warn_once_per_epoch(dims, fallback):
    module = _module()
    method = CFMTraining(module, dims=dims)
    compute_loss = method.compute_loss

    def with_fallback(batch, *, generator):
        loss, metrics = compute_loss(batch, generator=generator)
        return loss, {**metrics, "coupling_fallback": torch.tensor(fallback)}

    method.compute_loss = with_fallback
    plan = TrainingPlan(method, torch.optim.SGD(module.parameters(), lr=0.1))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", RuntimeWarning)
        _trainer(max_steps=3, limit_val_batches=0).fit(plan, datamodule=_datamodule(_adata(), split_by="split"))
    fell_back = [str(w.message) for w in record if "fell back to random pairs" in str(w.message)]
    assert fell_back == (
        [
            "3 of 3 training batches in epoch 0 fell back to random pairs: the OT plan was non-finite or all zero. Scale the cost (`scale_cost='mean'`) or raise `epsilon`."
        ]
        if fallback
        else []
    )


def test_accumulated_micro_batches_draw_apart(dims):
    keys = _train_keys(dims, accumulate_grad_batches=2)
    assert len(keys) == 4
    assert len(set(keys)) == 4


def test_ranks_draw_apart(dims, monkeypatch):
    rank0 = _train_keys(dims)
    monkeypatch.setattr(TrainingPlan, "global_rank", property(lambda self: 1))
    rank1 = _train_keys(dims)
    assert not set(rank0) & set(rank1)


def test_same_seed_same_draws(dims):
    assert _train_keys(dims, seed=3) == _train_keys(dims, seed=3) != _train_keys(dims, seed=4)


class _Spy(torch.nn.Module):
    """A metric that records what validation scores."""

    def __init__(self):
        super().__init__()
        self.preds = []

    def update(self, preds, targets):
        self.preds.append(preds)


def _noise_inference(dims: DataDimensions, n_samples: int) -> ODEInference:
    """A zero velocity field generating from noise: every sample is its standard normal noise."""
    module = _module()
    for p in module.parameters():
        torch.nn.init.zeros_(p)
    return ODEInference(module, ODEInferenceConfig(generate_from_noise=True, n_samples=n_samples, n_steps=2), dims=dims)


def test_validation_scores_every_sample(dims):
    """Distributional metrics see the samples, not their mean, whose variance shrinks by 1 / n_samples."""
    inference = _noise_inference(dims, n_samples=16)
    plan = TrainingPlan(CFMTraining(inference.module, dims=dims), inference_method=inference, metrics={"spy": _Spy()})
    dmod = _datamodule(_adata(), split_by="split")
    dmod.setup("fit")
    batch = next(iter(dmod.val_dataloader()[0]))
    plan.validation_step(batch, 0)
    (preds,) = plan.metrics[plan._val_names[0]]["spy"].preds
    assert preds.shape == (16 * batch["target_state"].shape[0], 2)
    assert 0.5 < preds.var().item() < 2


@pytest.mark.parametrize("n_samples", [None, 1])
def test_predict_adata_one_sample_unchanged(paired, dims, n_samples):
    dmod, adata = paired
    inference = ODEInference(_module(), ODEInferenceConfig(n_steps=2, n_samples=n_samples), dims=dims)
    samples = predict_adata(dmod.dm, dmod.data_dims, inference, adata)
    mean = predict_adata(dmod.dm, dmod.data_dims, inference, adata, aggregate="mean")
    assert samples.n_obs == mean.n_obs == 30
    np.testing.assert_array_equal(samples.X, mean.X)
    pd.testing.assert_frame_equal(samples.obs.drop(columns="sample_idx", errors="ignore"), mean.obs)


def test_predict_adata_aggregate(paired, dims):
    """One row per (row, sample) by default, unshrunk; `aggregate="mean"` is the per-row mean with raw samples."""
    dmod, adata = paired
    inference = _noise_inference(dims, n_samples=16)
    pred, raw = predict_adata(dmod.dm, dmod.data_dims, inference, adata, return_raw=True)
    mean = predict_adata(dmod.dm, dmod.data_dims, inference, adata, aggregate="mean")

    assert pred.n_obs == 30 * 16 and mean.n_obs == 30
    assert "raw_samples" not in pred.obsm
    np.testing.assert_array_equal(pred.obs["sample_idx"], np.tile(np.arange(16), 30))
    pd.testing.assert_frame_equal(
        pred.obs.drop(columns="sample_idx").iloc[::16].reset_index(drop=True),
        mean.obs.reset_index(drop=True),
    )
    assert 0.5 < pred.X.var() < 2 and mean.X.var() < 0.2

    np.testing.assert_allclose(mean.X, np.asarray(raw.X))
    np.testing.assert_allclose(mean.obsm["raw_samples"].reshape(-1, 2), pred.X)
    np.testing.assert_allclose(pred.X.reshape(30, 16, 2).mean(1), mean.X, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_predict_adata_batched_matches_unbatched(paired, dims, batch_size):
    """Flowing from controls with the ODE draws no noise, so splitting each group of five into batches changes nothing."""
    dmod, adata = paired
    inference = _inference(_module(), dims)
    whole = predict_adata(dmod.dm, dmod.data_dims, inference, adata)
    batched = predict_adata(dmod.dm, dmod.data_dims, inference, adata, batch_size=batch_size)
    pd.testing.assert_frame_equal(batched.obs, whole.obs)
    np.testing.assert_allclose(batched.X, whole.X, rtol=1e-6, atol=1e-6)


def test_predict_adata_batched_from_noise(paired, dims):
    """Without a source the noise is sized by each batch's `n_obs`: one row per cell, each batch its own noise."""
    dmod, adata = paired
    inference = _noise_inference(dims, n_samples=1)
    whole = predict_adata(dmod.dm, dmod.data_dims, inference, adata, control_values_dict={})
    batched = predict_adata(dmod.dm, dmod.data_dims, inference, adata, control_values_dict={}, batch_size=2)
    pd.testing.assert_frame_equal(batched.obs, whole.obs)
    # the first batch of a group draws the unsplit run's noise; the rest draw their own
    first = (batched.obs.groupby(["cell_line", "drug"], observed=True).cumcount() < 2).to_numpy()
    np.testing.assert_allclose(batched.X[first], whole.X[first], rtol=1e-6, atol=1e-6)
    assert not np.allclose(batched.X[~first], whole.X[~first])


@pytest.mark.parametrize("batch_size", [None, 2])
def test_predict_adata_names_source_cells(dims, batch_size):
    """A zero velocity field returns its source, so each row's `source_obs_name` is the control it came from."""
    adata = _adata()
    adata = adata[(adata.obs["drug"] != "control") | adata.obs_names.isin(["0", "1", "20", "21"])].copy()
    dmod = _datamodule(adata, **GROUPS, control_values_dict={"drug": "control"})
    module = _module()
    for p in module.parameters():
        torch.nn.init.zeros_(p)
    pred = predict_adata(dmod.dm, dmod.data_dims, _inference(module, dims), adata, batch_size=batch_size)

    np.testing.assert_allclose(pred.X, adata[pred.obs["source_obs_name"]].X, atol=1e-6)
    # each group of five tiles its cell line's two controls, in obs order
    controls = {"c1": ["0", "1"], "c2": ["20", "21"]}
    for (cell_line, _), obs in pred.obs.groupby(["cell_line", "drug"], observed=True):
        assert list(obs["source_obs_name"]) == [controls[cell_line][i % 2] for i in range(5)]


def _val_batch(plan_kwargs=None):
    """A plan whose inference draws three samples per cell, and a batch of its first validation set."""
    inference = _noise_inference(_dims(), n_samples=3)
    plan = TrainingPlan(CFMTraining(inference.module, dims=_dims()), inference_method=inference, **(plan_kwargs or {}))
    dmod = _datamodule(_adata(), **GROUPS, split_by="split", control_values_dict={"drug": "control"})
    dmod.setup("fit")
    return plan, dmod


def test_validation_step_returns_named_outputs_row_aligned():
    plan, dmod = _val_batch({"return_outputs": True})
    batch = next(iter(dmod.val_dataloader()[0]))
    out = plan.validation_step(batch, 0)

    n = len(batch["target_state"])
    assert out["val_name"] == plan._val_names[0]
    assert out["preds"].shape == (3 * n, 2) and out["target"].shape == (n, 2)
    torch.testing.assert_close(out["source"], batch["source_state"].repeat(3, 1))  # sample-major, as `preds`


def test_group_ids_are_the_same_for_a_group_and_apart_between_groups():
    plan, dmod = _val_batch({"return_outputs": True})
    ids = {}
    for batch in dmod.val_dataloader()[0]:
        ids.setdefault(batch["group"], set()).add(plan.validation_step(batch, 0)["group"])
    assert len(ids) == 2 and all(len(v) == 1 for v in ids.values())  # (c1, b) and (c2, b): one id each
    assert len(set.union(*ids.values())) == 2
    assert all(isinstance(i, int) for i in set.union(*ids.values()))


def test_validation_step_predicts_only_when_asked():
    plan, dmod = _val_batch()
    assert plan.validation_step(next(iter(dmod.val_dataloader()[0])), 0) is None  # no metrics, outputs not asked for


def test_validation_step_refuses_rows_that_are_no_whole_number_of_samples():
    plan, dmod = _val_batch({"pred_transform": lambda x: x[1:], "return_outputs": True})
    with pytest.raises(ValueError, match="no whole number of samples"):
        plan.validation_step(next(iter(dmod.val_dataloader()[0])), 0)


def test_test_split_is_tested_not_validated(dims):
    adata = _adata()
    dm = _datamodule(adata, **GROUPS, split_by="split", control_values_dict={"drug": "control"}).dm
    dmod = FlowDataModule.from_adata(adata, dm, test_split="val2", batch_size=8)
    assert dmod.val_names == ["val1"]
    assert dmod.state_dict()["test_split"] == "val2"
    inference = _inference(_module(), dims)
    plan = TrainingPlan(CFMTraining(inference.module, dims=dims), inference_method=inference, val_names=dmod.val_names)

    class Record(pl.Callback):
        def __init__(self):
            self.outputs = []

        def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            self.outputs.append((batch["group"], outputs))

    record = Record()
    _trainer(callbacks=[record]).test(plan, datamodule=dmod)
    assert {group[1] for group, _ in record.outputs} == {"c"}  # val2 is drug `c`
    assert {out["val_name"] for _, out in record.outputs} == {"test"}
    with pytest.raises(ValueError, match="held out of training and validation"):
        FlowDataModule.from_adata(adata, dm, test_split="val2", val_splits=("val2",))
