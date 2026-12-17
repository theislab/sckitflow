"""Turning a run of predictions back into an ``AnnData``.

Free functions, not methods: reassembly is a pure transform of
``(predictions, dimensionalities)`` and holds no state of its own.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import fields
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from tqdm import tqdm

from sckitflow._random import PREDICT, generators
from sckitflow.core._data_utils import subscript_step_data
from sckitflow.core._types import PredictionData, StepData, concatenate_predictions
from sckitflow.core.methods._base import SupportsInference
from sckitflow.data._dims import DataDimensions
from sckitflow.data._manager import DataManager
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


def _aggregate_nodes_pred(
    data_dims: DataDimensions,
    all_preds: list[PredictionData],
    all_obs: list[pd.DataFrame],
    all_obsm: dict[str, list[np.ndarray]],
    *,
    return_raw: bool = False,
    aggregate: Literal["samples", "mean"] = "samples",
) -> AnnData | tuple[AnnData, PredictionData]:
    merged_pred = concatenate_predictions(all_preds)

    X_np = _to_numpy(merged_pred.X)

    obs_final = pd.concat(all_obs, axis=0, ignore_index=True)

    obsm_final = {k: np.concatenate(v, axis=0) for k, v in all_obsm.items()}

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
    elif aggregate not in ("samples", "mean"):
        raise ValueError(f"`aggregate` must be 'samples' or 'mean', got {aggregate!r}.")
    obs_final.index = obs_final.index.astype(str)

    pred_adata = AnnData(X=X_np, obs=obs_final, var=pd.DataFrame(index=data_dims.feature_names), obsm=obsm_final)

    if return_raw:
        return pred_adata, merged_pred

    return pred_adata


def _to_numpy(tensor: Any) -> np.ndarray:
    """Convert a torch tensor (or array-like) to a numpy array."""
    if tensor is None:
        return None

    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.array(tensor)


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
    cont_keys = (*loader.cond_cont_keys, *loader.src_cond_keys, *loader.resp_keys)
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

    all_obsm: dict[str, list[np.ndarray]] = defaultdict(list)
    for record in records:
        for key, val in record["obsm"].items():
            all_obsm[key].append(val)

    return _aggregate_nodes_pred(
        data_dims,
        # rebuild the frozen `PredictionData` the predict step had to take apart
        [r["preds_cls"](**r["preds_fields"]) for r in records],
        [r["obs"] for r in records],
        all_obsm,
        return_raw=return_raw,
        aggregate=aggregate,
    )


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
    control_values_dict: dict[str, str] | None = None,
    matched_keys: Mapping[tuple, tuple] | None = None,
    predict_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    batch_size: int | None = None,
) -> AnnData | tuple[AnnData, PredictionData]:
    """Predicts over ``adata``, one deterministic pass per group, into one `AnnData`.

    Batches are built in the module's dtype. With a built or loaded model, pass
    ``model.manager, model.dims, model.inference_method``.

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
    :param control_values_dict: Mapping from each condition level to its control value.
    :param matched_keys: ``{source group key: target group key}`` pairs for fixed matching.
    :param predict_kwargs: Forwarded to the inference method's ``predict``.
    :param seed: Each group's noise comes from generators derived from it and the group's position,
        keyed as in :meth:`~sckitflow.training.TrainingPlan.predict_step`, so both predict alike.
    :param batch_size: At most this many observations per ``predict`` call; a larger group is split into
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
    if control_values_dict == {} and manager.config.source_continuous_conditions:
        raise ValueError("Unpaired prediction has no source cells to read `source_continuous_conditions` from.")

    param = next(inference_method.module.parameters(), None)
    loader = manager.get_eval_loader(
        adata,
        to=None,
        dtype=None if param is None else param.dtype,
        max_per_group=max_per_group,
        require_target_state=require_target_state,
        control_values_dict=control_values_dict,
        matched_keys=matched_keys,
    )
    predict_kwargs = {} if predict_kwargs is None else predict_kwargs

    was_training = inference_method.module.training
    inference_method.module.eval()
    records = []
    try:
        for i, (step_data, leaf) in enumerate(tqdm(loader, total=len(loader), desc="Predicting")):
            n_obs = step_data["n_obs"]
            step = n_obs if batch_size is None else batch_size
            preds = []
            for j, start in enumerate(range(0, n_obs, step)):
                rows = torch.arange(start, min(start + step, n_obs))
                batch = step_data if len(rows) == n_obs else subscript_step_data(step_data, rows, rows)
                reference = next((t for t in (batch["target_state"], batch["source_state"]) if t is not None), None)
                generator = generators(seed, PREDICT, j, i, device=None if reference is None else reference.device)
                preds.append(inference_method.predict(batch, generator=generator, **predict_kwargs))
            records.append(prediction_record(loader, step_data, leaf, concatenate_predictions(preds)))
    finally:
        inference_method.module.train(was_training)

    return predictions_to_adata(
        dims,
        records,
        return_raw=return_raw,
        aggregate=aggregate,
    )
