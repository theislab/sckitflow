"""Deterministic condition-level scoring for matched perturbation experiments."""

from __future__ import annotations

import hashlib
import json
from itertools import batched
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from anndata.acc import A
from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator
from scipy.sparse import issparse
from torch import nn

from sckitflow.data._utils import RepField


class DecoderConfig(BaseModel):
    """Frozen latent-to-gene MLP saved as a tensor checkpoint."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["mlp"]
    path: Path

    def build(self, root: Path, genes: pd.Index | None) -> tuple[nn.Module, pd.Index]:
        """Load the checkpoint and check its gene order against the measured profiles."""
        blob = torch.load(root / self.path, weights_only=True, map_location="cpu")
        decoder_genes = pd.Index(blob["gene_ids"])
        if decoder_genes.empty or not decoder_genes.is_unique:
            raise ValueError(f"{self.path} must list a unique gene ID for each output")
        if genes is not None and not decoder_genes.equals(genes):
            raise ValueError(f"{self.path} has a different gene axis from the measured profiles")
        state = blob["state_dict"]
        layers: list[nn.Module] = []
        linear_weights = sorted(
            (int(key.split(".")[0]), value)
            for key, value in state.items()
            if key.endswith(".weight") and value.ndim == 2
        )
        for _, weight in linear_weights[:-1]:
            width, inputs = weight.shape
            layers.extend((nn.Linear(inputs, width), nn.LayerNorm(width), nn.GELU(), nn.Identity()))
        width, inputs = linear_weights[-1][1].shape
        layers.append(nn.Linear(inputs, width))
        net = nn.Sequential(*layers)
        net.load_state_dict(state)
        if width != len(decoder_genes):
            raise ValueError(f"{self.path} has {width} outputs and {len(decoder_genes)} gene IDs")
        return net.eval().requires_grad_(False), decoder_genes


class EvaluationConfig(BaseModel):
    """Score each held-out condition once with independently seeded target and control draws."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    split: str = "test"
    seed: int = 0
    target_cells: PositiveInt
    control_cells: PositiveInt
    control_key: str | None = None
    key_columns: tuple[str, ...] | None = None
    measured: RepField
    measured_names: Literal["decoder"] | Path | None = None
    decoder: DecoderConfig | None = None
    expected_cells_sha1: str | None = None
    deg_top_k: tuple[PositiveInt, ...] = ()

    @model_validator(mode="after")
    def _check_genes(self):
        if self.measured_names == "decoder" and self.decoder is None:
            raise ValueError("measured_names: decoder requires a decoder")
        return self

    def required_fields(self) -> list:
        """Return the fields used exclusively by evaluation."""
        return [self.measured, *([A.obs[self.control_key]] if self.control_key is not None else [])]


def _seed(seed, stream, key):
    payload = f"{seed}|{stream}|{'|'.join(map(str, key))}".encode()
    return int.from_bytes(hashlib.sha1(payload).digest()[:8], "little")


def _sample(pool, names, n, config, *, stream, key):
    order = pool[np.argsort(names[pool], kind="stable")]
    rng = np.random.default_rng(_seed(config.seed, stream, key))
    return order[rng.choice(len(order), n, replace=len(order) < n)]


def _read_rows(parts, rep, rows):
    offsets = np.cumsum([0, *(part.n_obs for part in parts)])
    out = None
    for part, lo, hi in zip(parts, offsets[:-1], offsets[1:], strict=True):
        select = (rows >= lo) & (rows < hi)
        if not select.any():
            continue
        indices, inverse = np.unique(rows[select] - lo, return_inverse=True)
        if not rep.isin(part):
            raise ValueError(f"source is missing {rep!r}")
        array = part[rep]
        values = array.oindex[indices] if hasattr(array, "oindex") else array[indices]
        if issparse(values):
            values = values.toarray()
        values = np.asarray(values, dtype=np.float32)
        if out is None:
            out = np.empty((len(rows), values.shape[1]), dtype=np.float32)
        out[select] = values[inverse]
    return torch.from_numpy(out)


def _pearson(left, right):
    left, right = left - left.mean(), right - right.mean()
    return float((left @ right) / (left.norm() * right.norm()).clamp_min(1e-12))


def _top_degs(treatment, control, k):
    from anndata import AnnData
    from scanpy.tl import rank_genes_groups

    data = AnnData(
        torch.cat((control, treatment)).clamp_min(0).numpy(),
        obs=pd.DataFrame(
            {"group": pd.Categorical(["control"] * len(control) + ["treatment"] * len(treatment))},
            index=[str(i) for i in range(len(control) + len(treatment))],
        ),
    )
    rank_genes_groups(data, "group", groups=["treatment"], reference="control", method="wilcoxon")
    result = data.uns["rank_genes_groups"]
    adj = result["pvals_adj"]["treatment"]
    change = result["logfoldchanges"]["treatment"]
    finite = np.isfinite(change)
    positions = np.flatnonzero(finite & (adj <= 0.05))
    if not positions.size:
        positions = np.flatnonzero(finite)
    ranked = positions[np.argsort(-np.abs(change[positions]), kind="stable")[:k]]
    return list(result["names"]["treatment"][ranked])


def _draws(model, parts, config):
    manager = model.manager
    cols = list(manager.group_cols)
    split = model.spec.data.split_by
    if split is None or config.split == "train":
        raise ValueError("evaluation requires an explicitly declared held-out split")
    if manager.matched_keys or not manager.control_values_dict:
        raise ValueError("evaluation requires controls matched by group columns")
    match_cols = list(model.spec.data.groups or ())
    key_cols = list(config.key_columns or cols)
    if len(set(key_cols)) != len(key_cols) or not set(match_cols) <= set(key_cols) <= set(cols):
        raise ValueError("key_columns must be distinct group columns and include all control matching columns")
    obs_cols = list(dict.fromkeys([*cols, split, *([config.control_key] if config.control_key else [])]))
    obs = pd.concat([part.obs[obs_cols] for part in parts])
    names = obs.index.to_numpy(dtype=str)
    if not obs.index.is_unique:
        raise ValueError("evaluation requires unique obs names across sources")
    controls = (
        obs[config.control_key].astype(str).eq("True").to_numpy()
        if config.control_key
        else manager._is_control(obs, None)
    )
    selected = np.flatnonzero(~controls & obs[split].eq(config.split).to_numpy())
    target_groups = obs.iloc[selected].groupby(cols, observed=True, sort=False).indices
    control_rows = np.flatnonzero(controls)
    control_groups = (
        obs.iloc[control_rows].groupby(match_cols, observed=True, sort=False).indices
        if match_cols
        else {(): np.arange(len(control_rows))}
    )
    picks = {}
    seen = set()
    for leaf, indices in target_groups.items():
        leaf = leaf if isinstance(leaf, tuple) else (leaf,)
        fields = dict(zip(cols, leaf, strict=True))
        key = tuple(fields[col] for col in key_cols)
        match = tuple(fields[col] for col in match_cols)
        if key in seen:
            raise ValueError(f"key_columns merge distinct conditions at {key!r}")
        seen.add(key)
        lookup = match[0] if len(match) == 1 else match
        if lookup not in control_groups:
            raise ValueError(f"no controls for evaluation condition {leaf!r}")
        tgt = _sample(selected[indices], names, config.target_cells, config, stream="target", key=key)
        src = _sample(
            control_rows[control_groups[lookup]], names, config.control_cells, config, stream="source", key=key
        )
        picks[leaf] = (key, tgt, src)
    if not picks:
        raise ValueError(f"no target conditions in split {config.split!r}")
    return picks


@torch.inference_mode()
def evaluate(model, parts, config: EvaluationConfig, *, root: Path, output: Path) -> None:
    """Write per-condition gene-space scores, identity baselines and the sampled cells digest."""
    if model.inference_method is None:
        raise ValueError("evaluation requires an inference method")
    model.module.eval()
    param = next(model.module.parameters())
    if config.measured_names == "decoder":
        genes = None
    elif config.measured_names is not None:
        genes = pd.Index((root / config.measured_names).read_text().splitlines())
    else:
        genes = parts[0].var_names
        if any(not part.var_names.equals(genes) for part in parts[1:]):
            raise ValueError("the measured gene axis differs between sources; supply its name and order")
    decoder = nn.Identity()
    if config.decoder is not None:
        decoder, genes = config.decoder.build(root, genes)
        decoder = decoder.to(device=param.device)
    picks = _draws(model, parts, config)
    loader = model.manager.get_eval_loader(
        parts,
        max_per_group=1,
        target_groups=picks.keys(),
        control_values_dict={},
        require_target_state=False,
        dtype=param.dtype,
        device=str(param.device),
    )
    rows = []
    digests = {}
    source_rep = model.spec.data.source_sample_rep or model.spec.data.target_sample_rep
    # Coalesce disk reads for several conditions, with a bound on the dense working set.
    for batch in batched(loader, 16):
        keys, targets, controls = zip(*(picks[leaf] for _, leaf in batch), strict=True)
        measured = _read_rows(parts, config.measured, np.concatenate((*targets, *controls)))
        target_batches, control_batches = measured.split(
            (len(batch) * config.target_cells, len(batch) * config.control_cells)
        )
        source_batches = _read_rows(parts, source_rep, np.concatenate(controls)).split(config.control_cells)
        inputs = zip(
            batch,
            keys,
            source_batches,
            target_batches.split(config.target_cells),
            control_batches.split(config.control_cells),
            strict=True,
        )
        for (step, leaf), key, source, target_genes, control_genes in inputs:
            source = source.to(param)
            step["source_state"], step["n_obs"] = source, len(source)
            rng = torch.Generator(device=param.device).manual_seed(_seed(config.seed, "predict", key))
            predicted = model.inference_method.predict(step, generator=rng).X
            predicted = decoder(torch.as_tensor(predicted, device=param.device, dtype=param.dtype)).cpu()
            baseline = decoder(source).cpu()
            if predicted.shape[1] != len(genes) or target_genes.shape[1] != len(genes):
                raise ValueError("measured profiles and decoder outputs must share a gene axis")
            true_delta = target_genes.mean(dim=0) - control_genes.mean(dim=0)
            digest = hashlib.sha1(target_genes.numpy().tobytes() + control_genes.numpy().tobytes()).hexdigest()
            digests["|".join(map(str, key))] = digest
            row = dict(zip(loader.group_cols, leaf, strict=True), cells_sha1=digest)
            row["delta_pearson_recon"] = _pearson(predicted.mean(dim=0) - baseline.mean(dim=0), true_delta)
            row["delta_pearson_recon_identity"] = 0.0
            if config.deg_top_k:
                largest = max(config.deg_top_k)
                truth = _top_degs(target_genes, control_genes, largest)
                for tag, values in (("", predicted), ("_identity", baseline)):
                    ranked = _top_degs(values, control_genes, largest)
                    for k in config.deg_top_k:
                        actual, called = set(truth[:k]), set(ranked[:k])
                        n_total = len(actual) + len(called)
                        row[f"deg_dice_{k}{tag}"] = 2 * len(actual & called) / n_total if n_total else 0.0
            rows.append(row)
    if len(rows) != len(picks):
        raise ValueError(f"scored {len(rows)} of {len(picks)} conditions; check the controls and group columns")
    cells_sha1 = hashlib.sha1("".join(f"{key}={digests[key]};" for key in sorted(digests)).encode()).hexdigest()
    table = pd.DataFrame(rows)
    scores = {
        f"{config.split}_{col}": float(table[col].mean())
        for col in table
        if col.startswith(("delta_pearson_", "deg_dice_"))
    }
    scores.update(cells_sha1=cells_sha1, n_conditions=len(rows))
    table.to_csv(output / f"{config.split}_conditions.csv", index=False)
    (output / f"{config.split}_metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    if config.expected_cells_sha1 and cells_sha1 != config.expected_cells_sha1:
        raise ValueError(f"scored cells SHA-1 {cells_sha1}, expected {config.expected_cells_sha1}")
