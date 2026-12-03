"""Fit an sckitflow model from a project-owned experiment configuration."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
import torch
import yaml
from anndata.acc import A, AdRef, LayerAcc
from boundannbatch import open_adata
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt, model_validator
from scipy.sparse import issparse

from sckitflow import Model, ModelConfig
from sckitflow._evaluation import EvaluationConfig, evaluate
from sckitflow.core.metrics import METRICS_REGISTRY
from sckitflow.data._datamodule import FlowDataModule
from sckitflow.data._utils import RepField
from sckitflow.trainer import TrainingPlan


class SourceConfig(BaseModel):
    """One AnnData store, optionally with annchain output stores and constant obs labels."""

    model_config = ConfigDict(extra="forbid")
    path: Path
    overlays: tuple[Path, ...] = ()
    obs: dict[str, str] = Field(default_factory=dict)


class EncodingConfig(BaseModel):
    """A categorical lookup used by the model's data schema."""

    model_config = ConfigDict(extra="forbid")
    frame: str | None = None
    one_hot: str | None = None
    categories: tuple[str, ...] = ()
    zero: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if bool(self.frame) == bool(self.one_hot):
            raise ValueError("specify one of frame or one_hot")
        if (self.categories and self.frame) or (self.zero and self.one_hot):
            raise ValueError("categories apply to one_hot and zero applies to frame")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be unique")
        return self


class FitConfig(BaseModel):
    """Optimizer, sampling, and Lightning settings for one fit."""

    model_config = ConfigDict(extra="forbid")
    steps: PositiveInt
    batch_size: PositiveInt
    lr: PositiveFloat
    optimizer: Literal["adam", "adamw"] = "adam"
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    accelerator: Literal["auto", "cpu", "gpu", "mps"] = "auto"
    validation_batches: NonNegativeInt = 0
    validation_metrics: tuple[Literal["r_squared", "e-dist", "e-dist-sq", "mmd"], ...] = ("r_squared",)
    log_every_n_steps: PositiveInt = 100
    checkpoint_every_n_steps: PositiveInt | None = None
    resume_from: Path | None = None


class RunConfig(BaseModel):
    """Data, model spec, and run settings. Paths are relative to the YAML file."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    sources: tuple[SourceConfig, ...] = Field(min_length=1)
    output: Path
    model: ModelConfig
    fit: FitConfig
    evaluation: EvaluationConfig | None = None
    in_memory: tuple[RepField, ...] = ()
    encodings: dict[str, EncodingConfig] = Field(default_factory=dict)
    feature_panel: Path | None = None
    shared_features: PositiveInt | None = None

    @model_validator(mode="after")
    def _check_options(self) -> Self:
        if self.feature_panel is not None and self.shared_features is not None:
            raise ValueError("specify feature_panel or shared_features")
        if (self.fit.validation_batches or self.evaluation is not None) and self.model.inference is None:
            raise ValueError("validation and evaluation require a model inference spec")
        return self


def _open_source(source, root, refs, uns):
    path = root / source.path
    refs = [ref for ref in refs if not (isinstance(ref, AdRef) and ref.idx in source.obs)]
    if source.overlays:
        from annchain import View

        view = View(path, [root / p for p in source.overlays])
        fields = [tuple(A.to_json(ref)[:2]) for ref in refs]
        fields.extend(("uns", key) for key in uns)
        adata = view.read([field for field in fields if field in view.fields], backed=True)
    else:
        # A table or a role-specific rep can come from another store. DataManager checks the reps each role reads.
        adata = open_adata(path, *refs, A.obs.index, uns_keys=uns, missing="skip")
    for col, value in source.obs.items():
        adata.obs[col] = pd.Categorical.from_codes(np.zeros(adata.n_obs, dtype=np.int8), [value])
    required_cols = {ref.idx for ref in refs if isinstance(ref, AdRef)} - {"split"}
    if missing := required_cols.difference(adata.obs):
        raise KeyError(f"{path} lacks obs columns {sorted(missing)}")
    return adata


def _add_encodings(parts, encodings):
    for name, encoding in encodings.items():
        if encoding.one_hot is not None:
            observed = {str(value): value for part in parts for value in part.obs[encoding.one_hot].dropna().unique()}
            categories = encoding.categories or tuple(sorted(observed))
            keys = [observed.get(category, category) for category in categories]
            parts[0].uns[name] = dict(zip(keys, np.eye(len(keys), dtype=np.float32), strict=True))
            continue
        found = False
        for part in parts:
            if encoding.frame not in part.uns:
                continue
            frame = part.uns[encoding.frame]
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"uns[{encoding.frame!r}] must contain a DataFrame")
            values = frame.index
            if not values.is_unique:
                raise ValueError(f"uns[{encoding.frame!r}] has duplicate row labels")
            table = dict(zip(values, frame.to_numpy(dtype=np.float32), strict=True))
            for value in encoding.zero:
                table.setdefault(value, np.zeros(frame.shape[1], dtype=np.float32))
            part.uns[name] = table
            found = True
        if not found:
            raise KeyError(f"no source contains uns[{encoding.frame!r}]")


def _set_rep(adata, ref, array):
    if isinstance(ref, LayerAcc):
        if ref.k is None:
            adata.X = array
        else:
            adata.layers[ref.k] = array
    else:
        adata.obsm[ref.k] = array


def _select_panel(parts, refs, names):
    if names.empty or not names.is_unique or "" in names:
        raise ValueError("feature_panel must contain one unique feature name per line")
    selected = []
    for part in parts:
        indices = part.var_names.get_indexer(names)
        if (indices < 0).any():
            raise ValueError(f"feature_panel names features absent from a source: {list(names[indices < 0][:5])}")
        subset = type(part)(obs=part.obs, var=part.var.loc[names], obsm=dict(part.obsm), uns=dict(part.uns))
        for ref in refs:
            if isinstance(ref, LayerAcc) and ref.isin(part):
                array = part[ref]
                sliced = array.oindex[:, indices] if hasattr(array, "oindex") else array[:, indices]
                _set_rep(subset, ref, sliced.toarray() if issparse(sliced) else sliced)
        selected.append(subset)
    return selected


def _open_data(config, root, *, evaluation=False):
    refs, uns = config.model.data.build().get_required_fields()
    extra_cols = [A.obs[e.one_hot] for e in config.encodings.values() if e.one_hot is not None]
    refs = list(dict.fromkeys([*refs, *config.in_memory, *extra_cols]))
    if config.model.data.split_by is None:
        # A plain store can omit this field. If it has it, DataManager checks that it is declared.
        refs.append(A.obs["split"])
    if evaluation:
        refs.extend(config.evaluation.required_fields())
    uns = [k for k in uns if k not in config.encodings]
    uns.extend(e.frame for e in config.encodings.values() if e.frame is not None)
    parts = [_open_source(source, root, refs, uns) for source in config.sources]
    if config.feature_panel is not None:
        names = pd.Index((root / config.feature_panel).read_text().splitlines())
        parts = _select_panel(parts, refs, names)
    elif config.shared_features is not None:
        names = parts[0].var_names
        for part in parts[1:]:
            names = names.intersection(part.var_names)
        parts = _select_panel(parts, refs, names[: config.shared_features])
    for part in parts:
        for ref in config.in_memory:
            if ref.isin(part):
                _set_rep(part, ref, part[ref][:])
    _add_encodings(parts, config.encodings)
    return parts


def _write_run_config(config: RunConfig, root: Path, output: Path) -> None:
    resolved = config.model_dump(mode="json", exclude={"model"})
    resolved["output"] = str(output.resolve())
    resolved["model"] = config.model.to_spec()
    for source in resolved["sources"]:
        source["path"] = str((root / source["path"]).resolve())
        source["overlays"] = [str((root / path).resolve()) for path in source["overlays"]]
    evaluation = resolved["evaluation"] or {}
    for section, key in (
        (resolved, "feature_panel"),
        (resolved["fit"], "resume_from"),
        (evaluation, "measured_names"),
        (evaluation.get("decoder") or {}, "path"),
    ):
        if section.get(key) is not None and (key != "measured_names" or section[key] != "decoder"):
            section[key] = str((root / section[key]).resolve())
    (output / "run.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))


def train(config: RunConfig, *, root: Path) -> Model:
    """Train and save the model, with the held-out evaluation run after fitting."""
    import lightning.pytorch as pl

    fit = config.fit
    output = root / config.output
    if (output / "model" / "config.json").exists():
        raise FileExistsError(f"{output / 'model'} already contains a trained model")
    pl.seed_everything(fit.seed)
    parts = _open_data(config, root)
    model = config.model.build(parts)
    data = FlowDataModule(
        model.manager,
        model.dims,
        parts,
        n_train_steps=fit.steps,
        batch_size=fit.batch_size,
        val_splits=("val",) if fit.validation_batches else (),
        loader_kwargs={"seed": fit.seed},
    )
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[fit.optimizer]
    val_metrics = {name: METRICS_REGISTRY[name]() for name in fit.validation_metrics} if fit.validation_batches else {}
    plan = TrainingPlan(
        model.training_method,
        optimizer(model.module.parameters(), lr=fit.lr),
        seed=fit.seed,
        inference_method=model.inference_method,
        metrics=val_metrics,
    )
    callbacks = []
    if fit.checkpoint_every_n_steps:
        callbacks.append(
            pl.callbacks.ModelCheckpoint(
                dirpath=output / "checkpoints", every_n_train_steps=fit.checkpoint_every_n_steps, save_last=True
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    _write_run_config(config, root, output)
    trainer = pl.Trainer(
        max_steps=fit.steps,
        accelerator=fit.accelerator,
        devices=1,
        limit_val_batches=fit.validation_batches,
        logger=pl.loggers.CSVLogger(output, name="training", version=""),
        log_every_n_steps=fit.log_every_n_steps,
        callbacks=callbacks,
        enable_checkpointing=bool(callbacks),
        enable_progress_bar=False,
    )
    checkpoint = root / fit.resume_from if fit.resume_from is not None else None
    trainer.fit(plan, datamodule=data, ckpt_path=checkpoint)
    model.save_pretrained(output / "model")
    if config.evaluation is not None:
        del trainer, data, parts
        evaluate(model, _open_data(config, root, evaluation=True), config.evaluation, root=root, output=output)
    return model


def main() -> None:
    """Run a YAML experiment or score its saved model."""
    parser = argparse.ArgumentParser(prog="sckitflow")
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="Override the run output directory")
    args = parser.parse_args()
    root = args.config.resolve().parent
    spec = yaml.safe_load(args.config.read_text())
    spec["model"] = ModelConfig.from_spec(spec["model"])
    config = RunConfig.model_validate(spec)
    if args.output is not None:
        config.output = args.output.resolve()
    if args.command == "train":
        train(config, root=root)
    else:
        if config.evaluation is None:
            parser.error("this run has no evaluation block")
        parts = _open_data(config, root, evaluation=True)
        output = root / config.output
        model = Model.from_pretrained(output / "model", parts)
        evaluate(model, parts, config.evaluation, root=root, output=output)


if __name__ == "__main__":
    main()
