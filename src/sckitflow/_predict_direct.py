"""Direct prediction from input observations and a table of requested conditions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from anndata.acc import LayerAcc

from sckitflow._predict import SAMPLE_COL, SOURCE_COL, _get_pred_traj, _to_numpy
from sckitflow._random import PREDICT, generators
from sckitflow.core._types import StepData, VfFn, new_step_data
from sckitflow.core.methods._base import _placement_of
from sckitflow.core.methods.inference._ode import ODEInference
from sckitflow.data._utils import is_obs_column
from sckitflow.data.conditions import GroupConditionConfig, SourceConditionConfig, TargetConditionConfig

if TYPE_CHECKING:
    from sckitflow._model import Model

SOURCE_IDX_COL = "source_idx"
CONDITION_IDX_COL = "condition_idx"
CONDITION_ID_COL = "condition_id"


def _has_source_encoder(model: Model) -> bool:
    return getattr(model.spec.module, "source_encoder", None) is not None


def _starts_from_cells(model: Model) -> bool:
    """Whether the flow integrates from its input cells rather than from noise, as it trained."""
    method = model.inference_method
    return (
        isinstance(method, ODEInference)
        and method.probability_path.start.from_source
        and model.spec.data.source is not None
    )


def _conditions(model: Model, conditions: Mapping[str, Any] | pd.DataFrame | None) -> pd.DataFrame:
    if conditions is None:
        conditions = {}
    if not isinstance(conditions, Mapping | pd.DataFrame):
        raise TypeError("conditions must be a mapping or DataFrame.")
    table = conditions if isinstance(conditions, pd.DataFrame) else pd.DataFrame([conditions])
    if len(table) == 0 or not table.columns.is_unique:
        raise ValueError("Provide at least one condition and unique condition columns.")
    specs = model.spec.data.conditions
    groups = {col for spec in specs.values() if isinstance(spec, GroupConditionConfig) for col in spec.columns}
    targets = {name for name, spec in specs.items() if isinstance(spec, TargetConditionConfig)}
    if ambiguous := groups & targets & set(table.columns):
        raise ValueError(f"Ambiguous group and target conditions: {ambiguous}.")
    allowed = groups | targets
    reserved = {SAMPLE_COL, SOURCE_COL, SOURCE_IDX_COL, CONDITION_IDX_COL, CONDITION_ID_COL}
    if collisions := allowed & reserved:
        raise ValueError(f"Condition names overlap prediction metadata: {collisions}.")
    if unknown := set(table.columns) - allowed:
        raise ValueError(f"Unknown or source-only conditions: {unknown}. Expected a subset of {allowed}.")
    if table.isna().any().any():
        raise ValueError("Missing values in requested conditions.")
    return table


def _groups(model: Model, adata: AnnData | None, condition: dict):
    """Only group encodings need homogeneous batches. Keep original positions for reassembly."""
    frame = pd.DataFrame(index=range(1 if adata is None else adata.n_obs))
    for spec in model.spec.data.conditions.values():
        if isinstance(spec, GroupConditionConfig):
            for col in spec.columns:
                if col in condition:
                    if not pd.api.types.is_scalar(condition[col]):
                        raise ValueError(f"Group condition {col!r} must be scalar. Pass a DataFrame for several.")
                    frame[col] = condition[col]
                elif adata is not None and col in adata.obs:
                    frame[col] = adata.obs[col].to_numpy()
                else:
                    raise ValueError(f"Missing group condition {col!r}.")
    if frame.isna().any().any():
        raise ValueError("Missing group conditions in input observations.")
    if len(frame.columns) == 0:
        yield frame.iloc[:1], np.arange(len(frame))
    else:
        for rows in frame.groupby(list(frame.columns), sort=False, observed=True).indices.values():
            yield frame.iloc[rows[:1]], rows


def _batch(model: Model, cells: AnnData | None, group: pd.DataFrame, condition: dict) -> StepData:
    device, dtype = _placement_of(model.module)
    n = 1 if cells is None else cells.n_obs

    def tensor(x):
        if hasattr(x, "toarray"):
            x = x.toarray()
        return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)

    cfg = model.spec.data
    step = new_step_data(n_obs=n)
    method = model.inference_method
    flow = isinstance(method, ODEInference)
    # A noise prior may receive measurements only via guidance. Their width and even
    # their feature space are independent of the state being generated.
    needs_state = (
        not flow or _starts_from_cells(model) or _has_source_encoder(model) or cfg.source_sample_rep is not None
    )
    if cells is not None and needs_state:
        own_space = flow and cfg.source_sample_rep is not None
        rep = cfg.source_sample_rep if own_space else cfg.target_sample_rep
        width = model.dims.source_state_dim if own_space else model.dims.state_dim
        names = model.dims.source_feature_names if own_space else model.dims.feature_names
        if isinstance(rep, LayerAcc) and not cells.var_names.equals(names):
            raise ValueError("Input features must be in model feature order.")
        state = tensor(cells[rep])
        if state.shape != (n, width):
            raise ValueError(f"Expected {width} input features in {rep}, got {state.shape}.")
        step["source_state" if flow else "target_state"] = state

    def encode(spec, name, values):
        try:
            return spec.encode(name, values, model._condition_tables)
        except KeyError as err:
            raise KeyError(
                f"No entry for {err.args[0]!r} in .uns[{spec.encoding!r}] of the data the model was built from."
            ) from None

    groups, source, target = {}, {}, {}
    for name, spec in cfg.conditions.items():
        if isinstance(spec, GroupConditionConfig):
            groups[name] = tensor(encode(spec, name, group))
            continue
        if name in condition and isinstance(spec, TargetConditionConfig):
            if is_obs_column(spec.ref):
                values = encode(spec, name, pd.Series([condition[name]], name=spec.ref.idx))
            else:
                values = np.asarray(condition[name]).reshape(1, -1)
            value = tensor(values).expand(n, -1)
        elif cells is None:
            raise ValueError(f"Condition {name!r} requires input cells or an explicit target value.")
        elif is_obs_column(spec.ref):
            value = tensor(encode(spec, name, cells.obs[spec.ref.idx]))
        else:
            names = model.dims.condition_feature_names.get(name)
            if names is not None and not cells.var_names.equals(names):
                raise ValueError(f"Input features for condition {name!r} must be in model feature order.")
            value = tensor(cells[spec.ref])
        width = model.dims.condition_continuous_dims[name]
        if value.shape != (n, width):
            raise ValueError(f"Expected {width} features for condition {name!r}, got {value.shape}.")
        (source if isinstance(spec, SourceConditionConfig) else target)[name] = value
    step.update(
        target_group_data=groups or None, source_condition_data=source or None, target_condition_data=target or None
    )
    return step


@torch.no_grad()
def predict_direct(
    model: Model,
    adata: AnnData | None,
    *,
    conditions: Mapping[str, Any] | pd.DataFrame | None,
    n_samples: int | None,
    batch_size: int | None,
    seed: int,
    guidance: Callable[[VfFn, AnnData | None], VfFn] | None,
) -> AnnData:
    """Predict for one row of ``conditions`` at a time."""
    method = model.inference_method
    if method is None:
        raise ValueError("This model has no inference method.")
    if adata is not None and adata.n_obs == 0:
        raise ValueError("Input cells cannot be empty. Omit adata to generate from noise.")
    for name, value in (("batch_size", batch_size), ("n_samples", n_samples)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 1):
            raise ValueError(f"{name} must be a positive integer.")
    flow = isinstance(method, ODEInference)
    if not flow and (adata is None or guidance is not None or n_samples not in (None, 1)):
        raise ValueError("Custom reconstruction requires input cells and a single draw without ODE guidance.")
    if flow and method.latent is not None:
        raise ValueError("For a fixed latent, call inference_method.predict directly.")
    if adata is None and (
        _starts_from_cells(model) or model.dims.source_state_dim is not None or _has_source_encoder(model)
    ):
        raise ValueError("This model starts from input cells. Pass adata.")
    draws = n_samples
    if draws is None:
        draws = method.config.n_samples if flow and method.config.n_samples is not None else 1
    if adata is not None and _starts_from_cells(model):
        if n_samples is not None and n_samples > 1:
            raise ValueError("A deterministic flow from input cells produces one draw per cell.")
        draws = 1
    conditions = _conditions(model, conditions)
    device, _ = _placement_of(model.module)
    training = model.module.training
    model.module.eval()
    outputs, metadata, trajectories = [], [], []
    try:
        for i in range(len(conditions)):
            condition = {key: conditions[key].iat[i] for key in conditions.columns}
            for group, rows in _groups(model, adata, condition):
                count = draws if adata is None else len(rows)
                size = count if batch_size is None else batch_size
                for start in range(0, count, size):
                    idx = rows[start : start + size]
                    cells = None if adata is None else adata[idx]
                    step = _batch(model, cells, group, condition)
                    samples = min(size, count - start) if cells is None else draws
                    rng = generators(seed, PREDICT, len(outputs), device=device)
                    if flow:
                        transform = None if guidance is None else lambda vf, batch=cells: guidance(vf, batch)
                        pred = method.predict(
                            step,
                            generator=rng,
                            n_samples=samples,
                            velocity_transform=transform,
                            n_obs=None if cells is None else len(idx),
                        )
                    else:
                        pred = method.predict(step, generator=rng)
                    n = 1 if cells is None else len(idx)
                    x = pred.X if pred.raw_samples is None else pred.raw_samples.transpose(0, 1).flatten(0, 1)
                    if x.shape != (n * samples, model.dims.state_dim):
                        raise ValueError(f"Inference returned {x.shape} for {n} inputs and {samples} draws.")
                    outputs.append(_to_numpy(x))
                    if pred.traj is not None:
                        traj = _get_pred_traj(pred)
                        if traj.ndim == 4:
                            traj = traj.transpose(0, 2, 1, 3).reshape(len(x), traj.shape[1], -1)
                        trajectories.append(traj)
                    obs = group.iloc[np.zeros(len(x), dtype=int)].reset_index(drop=True)
                    for key, value in condition.items():
                        obs[key] = [value] * len(x)
                    obs[CONDITION_IDX_COL] = i
                    obs[CONDITION_ID_COL] = [conditions.index[i]] * len(x)
                    if cells is not None:
                        obs[SOURCE_COL] = cells.obs_names.repeat(samples)
                        obs[SOURCE_IDX_COL] = np.repeat(idx, samples)
                    obs[SAMPLE_COL] = np.tile(np.arange(samples), n) + (start if cells is None else 0)
                    metadata.append(obs)
    finally:
        model.module.train(training)

    obs = pd.concat(metadata, ignore_index=True)
    order = obs.sort_values([CONDITION_IDX_COL, SOURCE_IDX_COL, SAMPLE_COL]).index if adata is not None else obs.index
    obs = obs.loc[order].reset_index(drop=True)
    obs.index = obs.index.astype(str)
    obsm = {"trajectory": np.concatenate(trajectories)[order]} if trajectories else {}
    return AnnData(np.concatenate(outputs)[order], obs=obs, var=pd.DataFrame(index=model.dims.feature_names), obsm=obsm)
