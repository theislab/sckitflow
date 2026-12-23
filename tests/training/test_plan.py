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

from sckitflow._predict import predict_adata, predictions_to_adata
from sckitflow.core._types import PredictionData
from sckitflow.core.methods import (
    CFMTraining,
    FlowConfig,
    ODEInference,
    ODEInferenceConfig,
)
from sckitflow.core.nn import MLPConfig, NeuralVelocity, NeuralVelocityConfig
from sckitflow.core.nn.blocks._time_features import TorchCFMTimeFeaturesConfig
from sckitflow.core.probability_paths import AffinePathConfig, NoiseStartConfig, SourceStartConfig
from sckitflow.data import DataManagerConfig, FlowDataModule, GroupConditionConfig
from sckitflow.data._dims import DataDimensions
from sckitflow.data._group_encoders import OneHotEncoderConfig
from sckitflow.training import TrainingPlan

DRUGS = ("control", "a", "b", "c")
DRUG = {"target_group_by": ("drug",), "conditions": {"drug": GroupConditionConfig(columns=("drug",), encoding="drug")}}
# Targets draw controls of their own cell line, which the model sees too.
GROUPS = {
    "target_group_by": ("cell_line", "drug"),
    "match_on": ("cell_line",),
    "conditions": {
        "cell_line": GroupConditionConfig(
            columns=("cell_line",), encoding=OneHotEncoderConfig(categories=("c1", "c2"))
        ),
        "drug": GroupConditionConfig(columns=("drug",), encoding="drug"),
    },
}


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
        condition_reps_dims={"cell_line": 2, "drug": 3},
        condition_continuous_dims=None,
        response_reps_dims=None,
        response_continuous_dims=None,
        source_lin_dim=None,
        source_quad_dim=None,
        target_lin_dim=None,
        target_quad_dim=None,
    )


@pytest.fixture
def dims() -> DataDimensions:
    return _dims()


def _datamodule(adata: AnnData, **dm_kwargs) -> FlowDataModule:
    dm = DataManagerConfig(target_sample_rep=A.X, **{**DRUG, **dm_kwargs}).build()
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


NOISE = FlowConfig(source_role="none", path=AffinePathConfig(start=NoiseStartConfig())).build()
TRANSPORT = FlowConfig(source_role="start", path=AffinePathConfig(start=SourceStartConfig())).build()


def _inference(module: torch.nn.Module, dims: DataDimensions) -> ODEInference:
    return ODEInference(
        module, ODEInferenceConfig(n_steps=2), dims=dims, initial_distribution=NOISE.path.initial_distribution
    )


def _fit(module: torch.nn.Module, dims: DataDimensions, seed: int) -> dict[str, torch.Tensor]:
    plan = TrainingPlan(
        CFMTraining(module, dims=dims, flow=NOISE),
        torch.optim.SGD(module.parameters(), lr=0.1),
        seed=seed,
    )
    _trainer(limit_val_batches=0).fit(plan, datamodule=_datamodule(_adata(), split_by="split"))
    return {k: v.clone() for k, v in module.state_dict().items()}


def test_fit_logs_loss_and_updates_weights(dims):
    module = _module()
    before = copy.deepcopy(module.state_dict())
    plan = TrainingPlan(CFMTraining(module, dims=dims, flow=NOISE), torch.optim.SGD(module.parameters(), lr=0.1))
    trainer = _trainer(limit_val_batches=0)
    trainer.fit(plan, datamodule=_datamodule(_adata(), split_by="split"))

    assert trainer.global_step == 3
    assert torch.isfinite(trainer.callback_metrics["loss"])
    assert any(not before[k].equal(v) for k, v in module.state_dict().items())


def _validate(val_names: tuple[str, ...], dims: DataDimensions) -> dict[str, torch.Tensor]:
    module = _module()
    plan = TrainingPlan(
        CFMTraining(module, dims=dims, flow=NOISE),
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
        CFMTraining(module, dims=dims, flow=NOISE),
        torch.optim.SGD(module.parameters()),
        metrics={"mse": torchmetrics.MeanSquaredError()},
    )
    trainer = _trainer(max_steps=2, val_check_interval=2, check_val_every_n_epoch=None, num_sanity_val_steps=0)
    trainer.fit(plan, datamodule=_datamodule(_adata(), split_by="split"))
    assert not any("/" in k for k in trainer.callback_metrics)


def test_configure_optimizers(dims):
    module = _module()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    assert TrainingPlan(CFMTraining(module, dims=dims, flow=NOISE), optimizer).configure_optimizers() is optimizer

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    config = TrainingPlan(
        CFMTraining(module, dims=dims, flow=NOISE), optimizer, lr_scheduler=scheduler, lr_scheduler_interval="epoch"
    ).configure_optimizers()
    assert config == {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

    with pytest.raises(ValueError, match="without an optimizer"):
        TrainingPlan(CFMTraining(module, dims=dims, flow=NOISE)).configure_optimizers()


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
    return _datamodule(adata, **GROUPS, source={"drug": "control"}), adata


@pytest.mark.parametrize("batch_size", [None, 1, 2, 4, 20])
@pytest.mark.parametrize("override", [None, 5])
def test_predict_adata_unconditional(batch_size, override, monkeypatch):
    """No groups or conditions: one group of every cell, generated from noise, one row per sample."""
    adata = AnnData(np.random.default_rng(0).standard_normal((20, 2)).astype(np.float32))
    dmod = FlowDataModule.from_adata(adata, DataManagerConfig(target_sample_rep=A.X).build(), batch_size=8)
    inference = ODEInference(
        _module(),
        ODEInferenceConfig(n_samples=3, n_steps=2, return_trajectory=True),
        dims=dmod.data_dims,
        initial_distribution=NOISE.path.initial_distribution,
    )
    sizes = []
    forward = inference.module.forward

    def record_size(t, x, **kwargs):
        sizes.append(len(x))
        return forward(t, x, **kwargs)

    monkeypatch.setattr(inference.module, "forward", record_size)
    pred, raw = predict_adata(
        dmod.dm,
        dmod.data_dims,
        inference,
        adata,
        batch_size=batch_size,
        return_raw=True,
        predict_kwargs={"n_samples": override},
    )
    count = override or 3
    assert pred.shape == raw.X.shape == (count, 2)
    assert raw.raw_samples is None and raw.traj.shape == (2, 1, count, 2)
    assert max(sizes) <= (batch_size or count)
    np.testing.assert_array_equal(pred.X, pred.obsm["trajectory"][:, -1, 0])
    assert inference.config.n_samples == 3
    assert "source_obs_name" not in pred.obs


@pytest.mark.parametrize(
    ("n_samples", "latent", "kwargs", "expected"),
    [
        (None, None, {}, 1),
        (3, torch.zeros(10, 2), {}, 10),
        (3, None, {"n_samples": 0}, "positive"),
        (3, None, {"n_obs": 4}, "n_obs"),
    ],
)
def test_predict_adata_standalone_edge_cases(n_samples, latent, kwargs, expected):
    adata = AnnData(np.zeros((20, 2), dtype=np.float32))
    dmod = FlowDataModule.from_adata(adata, DataManagerConfig(target_sample_rep=A.X).build(), batch_size=8)
    config = ODEInferenceConfig(n_samples=n_samples, n_steps=2)
    inference = ODEInference(
        _module(), config, dims=dmod.data_dims, initial_distribution=NOISE.path.initial_distribution, latent=latent
    )

    def run():
        return predict_adata(dmod.dm, dmod.data_dims, inference, adata, batch_size=2, predict_kwargs=kwargs)

    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            run()
    else:
        assert run().n_obs == expected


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
    ("registered", "control", "expected_drugs"),
    [
        ({"drug": "control"}, None, {"a", "b", "c"}),
        ({"drug": "control"}, {}, set(DRUGS)),
        (None, {"drug": "control"}, {"a", "b", "c"}),
    ],
)
def test_predict_adata_control(registered, control, expected_drugs, dims):
    adata = _adata()
    dmod = _datamodule(adata, **GROUPS, source=registered)
    pred = predict_adata(dmod.dm, dmod.data_dims, _inference(_module(), dims), adata, source=control)
    assert set(pred.obs["drug"]) == expected_drugs


def test_missing_prediction_source_raises(dims):
    adata = _adata()
    dmod = _datamodule(adata, **GROUPS)
    with pytest.raises(ValueError, match="No eligible source"):
        predict_adata(dmod.dm, dmod.data_dims, _inference(_module(), dims), adata, source={"drug": "nonexistent"})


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
    trainer.fit(
        TrainingPlan(CFMTraining(module, dims=dims, flow=NOISE), torch.optim.SGD(module.parameters())), datamodule=dmod
    )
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
    method = CFMTraining(module, dims=dims, flow=NOISE)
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
    method = CFMTraining(module, dims=dims, flow=NOISE)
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

    def compute(self):
        return torch.tensor(0.0)

    def reset(self):
        self.preds = []


def _noise_inference(dims: DataDimensions, n_samples: int) -> ODEInference:
    """A zero velocity field generating from noise: every sample is its standard normal noise."""
    module = _module()
    for p in module.parameters():
        torch.nn.init.zeros_(p)
    return ODEInference(
        module,
        ODEInferenceConfig(n_samples=n_samples, n_steps=2),
        dims=dims,
        initial_distribution=NOISE.path.initial_distribution,
    )


def test_validation_scores_every_sample(dims):
    """Distributional metrics see the samples, not their mean, whose variance shrinks by 1 / n_samples."""
    inference = _noise_inference(dims, n_samples=16)
    plan = TrainingPlan(
        CFMTraining(inference.module, dims=dims, flow=NOISE),
        inference_method=inference,
        metrics={"spy": _Spy()},
    )
    dmod = _datamodule(_adata(), split_by="split")
    dmod.setup("fit")
    batch = next(iter(dmod.val_dataloader()[0]))
    out = plan.validation_step(batch, 0)
    (preds,) = plan.metrics[plan._val_names[0]]["spy"].preds
    assert out["preds"] is preds and out["source_index"] is None
    assert preds.shape == (16 * batch["target_state"].shape[0], 2)
    assert 0.5 < preds.var().item() < 2


@pytest.mark.parametrize("n_samples", [None, 1])
def test_predict_adata_one_sample_unchanged(paired, dims, n_samples):
    dmod, adata = paired
    inference = ODEInference(
        _module(),
        ODEInferenceConfig(n_steps=2, n_samples=n_samples),
        dims=dims,
        initial_distribution=TRANSPORT.path.initial_distribution,
    )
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
    inference = ODEInference(
        _module(), ODEInferenceConfig(n_steps=2), dims=dims, initial_distribution=TRANSPORT.path.initial_distribution
    )
    whole = predict_adata(dmod.dm, dmod.data_dims, inference, adata)
    batched = predict_adata(dmod.dm, dmod.data_dims, inference, adata, batch_size=batch_size)
    pd.testing.assert_frame_equal(batched.obs, whole.obs)
    np.testing.assert_allclose(batched.X, whole.X, rtol=1e-6, atol=1e-6)


def test_predict_adata_batched_from_noise(paired, dims):
    """Without a source the noise is sized by each batch's `n_obs`: one row per cell, each batch its own noise."""
    dmod, adata = paired
    inference = _noise_inference(dims, n_samples=1)
    whole = predict_adata(dmod.dm, dmod.data_dims, inference, adata, source={})
    batched = predict_adata(dmod.dm, dmod.data_dims, inference, adata, source={}, batch_size=2)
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
    dmod = _datamodule(adata, **GROUPS, source={"drug": "control"})
    module = _module()
    for p in module.parameters():
        torch.nn.init.zeros_(p)
    inference = ODEInference(
        module, ODEInferenceConfig(n_steps=2), dims=dims, initial_distribution=TRANSPORT.path.initial_distribution
    )
    pred = predict_adata(dmod.dm, dmod.data_dims, inference, adata, batch_size=batch_size)

    np.testing.assert_allclose(pred.X, adata[pred.obs["source_obs_name"]].X, atol=1e-6)
    # each group of five tiles its cell line's two controls, in obs order
    controls = {"c1": ["0", "1"], "c2": ["20", "21"]}
    for (cell_line, _), obs in pred.obs.groupby(["cell_line", "drug"], observed=True):
        assert list(obs["source_obs_name"]) == [controls[cell_line][i % 2] for i in range(5)]


@pytest.mark.parametrize("override", [None, 3])
def test_unconditional_group_draws_across_apis(override):
    adata = AnnData(np.ones((8, 2), dtype=np.float32), obsm={"cov": np.arange(8)[:, None]})
    dm = DataManagerConfig(target_sample_rep=A.X, target_continuous_covs=(A.obsm["cov"],)).build()
    dims = dm.get_data_dimensionalities(adata)
    inference = _noise_inference(dims, n_samples=5)
    kwargs = {"n_samples": override}
    plan = TrainingPlan(
        CFMTraining(inference.module, dims=dims, flow=NOISE),
        inference_method=inference,
        metrics={"spy": _Spy()},
        predict_kwargs=kwargs,
    )
    batch, _ = next(iter(dm.get_eval_loader(adata)))
    assert batch["target_response_data"]
    plan.validation_step(batch, 0)
    count = override or 5
    assert plan.metrics["val"]["spy"].preds[0].shape == (count, 2)
    records = _trainer().predict(plan, dataloaders=dm.get_eval_loader(adata))
    trainer_pred = predictions_to_adata(dims, records)
    for size in (None, 2):
        pred = predict_adata(dm, dims, inference, adata, batch_size=size, predict_kwargs=kwargs)
        assert pred.shape == trainer_pred.shape == (count, 2)
        assert not pred.obsm and not trainer_pred.obsm
        if size is None:
            np.testing.assert_array_equal(pred.X, trainer_pred.X)


def _paired_validation():
    adata = _adata()
    adata.obs.loc[adata.obs["drug"] == "control", "split"] = ["train", "val1", "val2", "train", "train"] * 2
    return _datamodule(adata, **GROUPS, split_by="split", source={"drug": "control"})


def test_validation_outputs(dims):
    dmod = _paired_validation()
    inference = _noise_inference(dims, n_samples=3)
    plan = TrainingPlan(
        CFMTraining(inference.module, dims=dims, flow=NOISE),
        inference_method=inference,
        metrics={"spy": _Spy()},
        val_names=dmod.val_names,
        target_transform=lambda x: x + 1,
    )
    seen = set()

    class Record(pl.Callback):
        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            seen.add((outputs["val_name"], outputs["group"]))
            torch.testing.assert_close(outputs["target"], batch["target_state"] + 1)
            source = batch["source_state"]
            assert outputs["preds"].shape == (3 * len(source), 2)
            torch.testing.assert_close(outputs["source_index"], torch.arange(len(source)).repeat(3))

    _trainer(callbacks=[Record()], limit_val_batches=1).validate(plan, datamodule=dmod)
    assert {(name, drug) for name, (_, drug) in seen} == {("val1", "b"), ("val2", "c")}


def test_validation_skips_unused_inference(dims):
    inference = _noise_inference(dims, n_samples=1)
    plan = TrainingPlan(CFMTraining(inference.module, dims=dims, flow=NOISE), inference_method=inference)
    assert plan.validation_step({}, 0) is None


def test_reduced_predictions_have_no_source_index(dims):
    inference = _noise_inference(dims, n_samples=2)
    plan = TrainingPlan(
        CFMTraining(inference.module, dims=dims, flow=NOISE),
        inference_method=inference,
        metrics={"spy": _Spy()},
        pred_transform=lambda x: x.mean(0, keepdim=True),
    )
    dmod = _paired_validation()
    dmod.setup("fit")
    out = plan.validation_step(next(iter(dmod.val_dataloader()[0])), 0)
    assert out["source_index"] is None
    assert out["preds"].shape == (1, 2)
