"""Turning a run of predictions back into an ``AnnData``.

Free functions, not methods: reassembly is a pure transform of
``(predictions, dimensionalities)`` and holds no state of its own.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from lightning.pytorch.utilities import move_data_to_device
from tqdm import tqdm

from sckitflow._random import PREDICT, generators
from sckitflow.core._data_utils import get_tensor_dict_from_data, subscript_step_data
from sckitflow.core._types import PredictionData, StepData, concatenate_predictions, new_step_data
from sckitflow.core.methods._base import SupportsInference
from sckitflow.core.methods.inference._ode import ODEInference
from sckitflow.data._dims import DataDimensions
from sckitflow.data._manager import DataManager
from sckitflow.data._sampling import Source
from sckitflow.data._utils import AnnDataLike

__all__ = ["prediction_record", "predictions_to_adata", "predict_adata"]

SAMPLE_COL = "sample_idx"
SOURCE_COL = "source_obs_name"


def _predict_empty(data_dims: DataDimensions, return_raw: bool) -> AnnData | tuple[AnnData, None]:
    """Returns empty anndata for prediction."""
    empty_adata = AnnData(
        X=np.empty((0, len(data_dims.feature_names))),
        var=pd.DataFrame(index=data_dims.feature_names),
    )
    return empty_adata if not return_raw else (empty_adata, None)


def _pred_obs_from_leaf(group_cols: tuple[str, ...], leaf: tuple, pred_obj: PredictionData) -> pd.DataFrame:
    """Rebuild a group's obs rows from its ``leaf`` (the ``group_by`` value tuple), one per predicted observation."""
    n_pred_obs = pred_obj.X.shape[0] if getattr(pred_obj, "X", None) is not None else 1
    # An unconditional run (no group columns) still needs one row per observation,
    # but the loader may still carry a sentinel leaf like ('g',): ignore it and
    # let the index size the frame. When group columns exist, require an exact match.
    cols = {col: np.repeat(val, n_pred_obs) for col, val in zip(group_cols, leaf, strict=True)} if group_cols else {}
    return pd.DataFrame(cols, index=pd.RangeIndex(n_pred_obs))


def _get_pred_traj(pred_obj: PredictionData) -> np.ndarray | None:
    if pred_obj.traj is None:
        return None

    n_obs = pred_obj.X.shape[0]
    traj_np = _to_numpy(pred_obj.traj)

    if traj_np.ndim == 2 and traj_np.shape[0] == n_obs:
        return traj_np
    elif traj_np.ndim == 3 and traj_np.shape[1] == n_obs:
        return np.transpose(traj_np, (1, 0, 2))
    elif traj_np.ndim == 4 and traj_np.shape[2] == n_obs:
        return np.transpose(traj_np, (2, 0, 1, 3))
    else:
        raise ValueError(
            "Trajectory array has incompatible shape for AnnData.obsm: "
            f"got {traj_np.shape}, expected first dimension to equal "
            f"n_obs ({n_obs}) or, for 3D trajectories, second "
            "dimension to equal n_obs so it can be transposed from "
            "(n_time_steps, n_obs, n_features) to "
            "(n_obs, n_time_steps, n_features)."
        )


def _get_pred_raw_samples(pred_obj: PredictionData) -> np.ndarray | None:
    raw_samples = getattr(pred_obj, "raw_samples", None)
    if raw_samples is None:
        return None

    X = getattr(pred_obj, "X", None)
    if X is None:
        raise ValueError("Prediction object should have the .X attribute.")
    n_obs = X.shape[0]

    samples_np = _to_numpy(raw_samples)
    if samples_np.ndim == 2 and samples_np.shape[0] == n_obs:
        return samples_np
    elif samples_np.ndim == 3 and samples_np.shape[1] == n_obs:
        return np.transpose(samples_np, (1, 0, 2))
    else:
        raise ValueError(
            "Samples array has incompatible shape for AnnData.obsm: "
            f"got {samples_np.shape}, expected data of shape "
            f"(n_obs, n_features) or (n_samples, n_obs, n_features)"
        )


def _get_pred_obsm_dict(
    step_data: StepData, pred_obj: PredictionData, cont_keys: tuple[str, ...]
) -> dict[str, np.ndarray]:
    obsm_dict: dict[str, np.ndarray] = {}
    traj = _get_pred_traj(pred_obj)
    if traj is not None:
        obsm_dict["trajectory"] = traj
    raw_samples = _get_pred_raw_samples(pred_obj)
    if raw_samples is not None:
        obsm_dict["raw_samples"] = raw_samples

    condition = {**(step_data["target_condition_data"] or {}), **(step_data.get("source_condition_data") or {})}
    response = step_data["target_response_data"] or {}
    for key in cont_keys:
        if key in condition:
            obsm_dict[key] = _to_numpy(condition[key])
        elif key in response:
            obsm_dict[key] = _to_numpy(response[key])
    return obsm_dict


def _to_numpy(tensor: Any) -> np.ndarray:
    """Convert a torch tensor (or array-like) to a numpy array."""
    if tensor is None:
        return None

    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.array(tensor)


def _prediction_batch(method: SupportsInference, batch: StepData) -> StepData:
    conditions = (batch.get(k) for k in ("target_condition_data", "source_condition_data", "target_group_data"))
    if (
        isinstance(method, ODEInference)
        and batch["source_state"] is None
        and not any(get_tensor_dict_from_data(c) for c in conditions)
    ):
        return new_step_data()
    return batch


def prediction_record(
    loader: Any,
    step_data: StepData,
    leaf: tuple,
    preds: PredictionData,
) -> dict[str, Any]:
    """Shapes one group's prediction into what :func:`predictions_to_adata` consumes.

    ``PredictionData`` is a frozen dataclass, and Lightning moves whatever a
    ``predict_step`` returns to CPU by rebuilding dataclasses through
    ``__setattr__`` -- which a frozen one refuses. So the class and its fields
    travel separately and are put back together at reassembly.

    :param loader: The eval loader the batch came from, for its column names.
    :param step_data: The batch that was predicted.
    :param leaf: The group's ``group_by`` value tuple.
    :param preds: What the inference method returned.
    """
    cont_keys = (*loader.target_obs_keys, *loader.source_obs_keys, *loader.resp_keys)
    obs = _pred_obs_from_leaf(loader.group_cols, leaf, preds)
    source_names = loader.source_obs_names.get(leaf)
    if source_names is not None:
        obs[SOURCE_COL] = source_names
    return {
        "preds_cls": type(preds),
        "preds_fields": {f.name: getattr(preds, f.name) for f in fields(preds)},
        "obs": obs,
        "obsm": _get_pred_obsm_dict(step_data, preds, cont_keys),
    }


def predictions_to_adata(
    data_dims: DataDimensions,
    records: list[dict[str, Any]],
    *,
    return_raw: bool = False,
    aggregate: Literal["samples", "mean"] = "samples",
) -> AnnData | tuple[AnnData, PredictionData]:
    """Reassembles one ``AnnData`` from what a prediction run produced.

    :param data_dims: The dimensionalities, for the output ``var`` index.
    :param records: One ``{"preds_cls", "preds_fields", "obs", "obsm"}`` per
        predicted group, as
        :meth:`~sckitflow.training.TrainingPlan.predict_step` returns them.
    :param return_raw: Also return the concatenated raw `PredictionData`.
    :param aggregate: How to lay out several samples per input row; see `predict_adata`.
    """
    if not records:
        return _predict_empty(data_dims, return_raw)

    keys = records[0]["obsm"].keys()
    if any(r["obsm"].keys() != keys for r in records):
        raise ValueError("Prediction groups must provide the same observation arrays.")
    obs_final = pd.concat([r["obs"] for r in records], ignore_index=True)
    obsm_final = {key: np.concatenate([r["obsm"][key] for r in records]) for key in keys}

    samples = obsm_final.get("raw_samples")
    if aggregate == "samples" and samples is not None and samples.ndim == 3:
        # one row per (input row, sample), row-major: each input row's samples are adjacent
        del obsm_final["raw_samples"]
        n_obs, n_samples = samples.shape[:2]
        X_np = samples.reshape(n_obs * n_samples, -1)
        obs_final = obs_final.iloc[np.repeat(np.arange(n_obs), n_samples)].reset_index(drop=True)
        obs_final[SAMPLE_COL] = np.tile(np.arange(n_samples), n_obs)
        for key, val in obsm_final.items():
            if key == "trajectory" and val.ndim == 4:  # (B, T, N, D) -> (B * N, T, D)
                obsm_final[key] = val.transpose(0, 2, 1, 3).reshape(n_obs * n_samples, val.shape[1], val.shape[3])
            else:
                obsm_final[key] = np.repeat(val, n_samples, axis=0)
    elif aggregate in ("samples", "mean"):
        X_np = np.concatenate([_to_numpy(r["preds_fields"]["X"]) for r in records])
    else:
        raise ValueError(f"`aggregate` must be 'samples' or 'mean', got {aggregate!r}.")
    obs_final.index = obs_final.index.astype(str)

    pred_adata = AnnData(X=X_np, obs=obs_final, var=pd.DataFrame(index=data_dims.feature_names), obsm=obsm_final)

    if return_raw:
        raw = [r["preds_cls"](**r["preds_fields"]) for r in records]
        return pred_adata, concatenate_predictions(raw)

    return pred_adata


@torch.inference_mode()
def predict_adata(
    manager: DataManager,
    dims: DataDimensions,
    inference_method: SupportsInference | None,
    adata: AnnDataLike,
    *,
    return_raw: bool = False,
    aggregate: Literal["samples", "mean"] = "samples",
    max_per_group: int | None = None,
    require_target_state: bool = True,
    source: Source | None = None,
    split: str | None = None,
    predict_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    batch_size: int | None = None,
) -> AnnData | tuple[AnnData, PredictionData]:
    """Predicts over ``adata``, one deterministic pass per group, into one `AnnData`.

    Batches are read on the CPU in the module's dtype and moved to its device one at a time. With a built or
    loaded model, pass ``model.manager, model.dims, model.inference_method``.

    A plain pass rather than ``Trainer.predict``: predicting needs no loop machinery, and our eval loader
    cannot shard, so multi-device prediction would silently duplicate rows. For a prediction writer or
    multi-device, drive `~sckitflow.training.TrainingPlan.predict_step` through a `lightning.Trainer`
    instead, passing ``dataloaders=manager.get_eval_loader(adata, ...)``.

    :param manager: The schema to read ``adata`` with, e.g. ``model.manager``.
    :param dims: The data's dimensions under ``manager``, e.g. ``model.dims``.
    :param inference_method: The method whose ``predict`` is called per group, e.g. ``model.inference_method``.
    :param adata: The input adata carrying the metadata to predict over, or several read as one dataset.
    :param return_raw: If ``True``, also return the concatenated `PredictionData`.
    :param aggregate: With several samples per input row (``n_samples``), ``"samples"`` returns one row per
        (input row, sample), the row's obs repeated and the sample's index in ``obs["sample_idx"]``.
        ``"mean"`` returns one row per input row holding the mean over samples, with every sample in
        ``obsm["raw_samples"]``. With one sample per row both give the same output. When predictions flow
        from (or are conditioned on) source cells, ``obs["source_obs_name"]`` names each row's source cell.
    :param max_per_group: Per-group cap on observations, forwarded to the eval loader.
    :param require_target_state: Whether ``adata`` must carry a target state representation.
    :param source: Override the source selector. An empty mapping requests unpaired prediction.
    :param split: Limit predictions to this split and shared rows.
    :param predict_kwargs: Forwarded to the inference method's ``predict``.
    :param seed: Each group's noise comes from generators derived from it and the group's position,
        keyed as in :meth:`~sckitflow.training.TrainingPlan.predict_step`, so both predict alike.
    :param batch_size: Maximum rows per call. For unconditional ODE generation, this
        splits the requested draws per group, independent of the dataset size.
        Standalone draws omit per-observation response metadata.
        For prediction over observations a larger group is split into
        consecutive batches whose predictions are concatenated back, so the output has the same rows. Bounds
        the forward pass memory. Batch ``j`` of group ``i`` draws its noise from the generators keyed
        ``(j, i)``, so the first batch matches the unsplit run and the rest draw their own. ``None`` predicts
        each group in one call.
    :raises ValueError: If ``inference_method`` is ``None``, as for a model built without one.
    """
    if inference_method is None:
        raise ValueError("Got no inference method; set `inference` in the `ModelConfig` to predict.")
    if batch_size is not None and batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    param = next(inference_method.module.parameters(), None)
    device = torch.device("cpu") if param is None else param.device
    loader = manager.get_eval_loader(
        adata,
        dtype=None if param is None else param.dtype,
        max_per_group=max_per_group,
        require_target_state=require_target_state,
        source=source,
        split=split,
    )
    predict_kwargs = {} if predict_kwargs is None else predict_kwargs

    was_training = inference_method.module.training
    inference_method.module.eval()
    records = []
    try:
        for i, (step_data, leaf) in enumerate(tqdm(loader, total=len(loader), desc="Predicting")):
            step_data = _prediction_batch(inference_method, step_data)
            standalone = isinstance(inference_method, ODEInference) and step_data["n_obs"] is None
            if standalone:
                if predict_kwargs.get("n_obs") is not None:
                    raise ValueError("Standalone draws have no input rows. Pass n_obs to ODEInference.predict.")
                requested = predict_kwargs.get("n_samples")
                count = (inference_method.config.n_samples or 1) if requested is None else requested
                if count < 1:
                    raise ValueError("n_samples must be positive.")
                if inference_method.latent is not None:
                    count = 1  # A fixed latent already contains every draw.
            else:
                count = step_data["n_obs"]
            step = count if batch_size is None else batch_size
            preds = []
            for j, start in enumerate(range(0, count, step)):
                stop = min(start + step, count)
                if standalone:
                    batch = step_data
                    kwargs = {**predict_kwargs, "n_samples": stop - start}
                else:
                    rows = torch.arange(start, stop)
                    batch = step_data if len(rows) == count else subscript_step_data(step_data, rows, rows)
                    kwargs = predict_kwargs
                batch = move_data_to_device(batch, device)
                generator = generators(seed, PREDICT, j, i, device=device)
                preds.append(inference_method.predict(batch, generator=generator, **kwargs))
            group = preds[0] if len(preds) == 1 else concatenate_predictions(preds)
            records.append(prediction_record(loader, step_data, leaf, group))
    finally:
        inference_method.module.train(was_training)

    return predictions_to_adata(
        dims,
        records,
        return_raw=return_raw,
        aggregate=aggregate,
    )
