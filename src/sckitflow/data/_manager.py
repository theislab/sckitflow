from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict, Unpack

import numpy as np
import pandas as pd
from anndata import AnnData
from anndata.acc import A, AdRef, ItemAcc, MultiAcc
from modelbinder.registry import ComponentConfig, component
from pydantic import Field, field_validator, model_validator

from sckitflow.data._sampling import Population, Source, SourceValue, normalize_source, selector_values

if TYPE_CHECKING:
    import torch

    from sckitflow.data._loader import EvalLoader, Loader

from sckitflow.data._dims import DataDimensions
from sckitflow.data._utils import (
    AnnDataLike,
    ObsColumn,
    Rep,
    RepField,
    as_adatas,
    is_obs_column,
    rep_key,
)
from sckitflow.data.conditions import GroupConditionConfig, SourceConditionConfig, TargetConditionConfig
from sckitflow.data.schemas import CouplingDataSchema, ResponseDataSchema, StateDataSchema

__all__ = ["DataManagerConfig", "LoaderKwargs", "DataManager"]


_DEFAULT_SPLIT_KEY = "split"


def _encoded(name: str) -> Rep:
    return A.obsm[f"_sckitflow_{name}"]


class _Selection(NamedTuple):
    """Physical partitions and files participating in each role."""

    adatas: list[AnnData]
    sources: Population
    targets: Population
    source_partitions: list[list[tuple]]
    target_partitions: list[list[tuple]]

    @property
    def roles(self) -> list[tuple[bool, bool]]:
        return [
            (len(src) > 0, len(tgt) > 0)
            for src, tgt in zip(self.source_partitions, self.target_partitions, strict=True)
        ]

    @property
    def source_keys(self) -> list[tuple]:
        return [k for part in self.source_partitions for k in part]

    @property
    def target_keys(self) -> list[tuple]:
        return [k for part in self.target_partitions for k in part]

    @property
    def splits(self) -> list[str]:
        """Split labels with eligible targets; a label only sources carry builds no loader."""
        keys = self.target_keys
        if not keys:
            raise ValueError("No eligible target observations.")
        names = self.targets.labels(keys)
        if "all" in names:
            names.extend(self.sources.labels(self.source_keys))
        return list(dict.fromkeys(name for name in names if name != "all")) or ["train"]

    def loader_args(self, split: str | None, match_on: tuple[str, ...]) -> dict:
        target_weights = self.targets.weights(self.target_keys, split)
        source_weights = self.sources.weights(self.source_keys, split)
        if len(target_weights) == 0:
            raise ValueError(f"No eligible target observations for split {split!r}.")
        if len(self.sources.selector) > 0:
            missing = self.targets.matched(target_weights, match_on) - self.sources.matched(source_weights, match_on)
            if len(missing) > 0:
                raise ValueError(f"No eligible source for split {split!r} matching {match_on}: {missing}")
        return {
            "target_weights": target_weights,
            "source_weights": source_weights if len(source_weights) > 0 else None,
            "source_partition_cols": self.sources.columns,
            "target_partition_cols": self.targets.columns,
            "role_files": {
                "source": [
                    i for i, keys in enumerate(self.source_partitions) if any(k in source_weights for k in keys)
                ],
                "target": [
                    i for i, keys in enumerate(self.target_partitions) if any(k in target_weights for k in keys)
                ],
            },
        }


class LoaderKwargs(TypedDict, total=False):
    """The :class:`~sckitflow.data._loader.Loader` options :meth:`~sckitflow.data.DataManager.get_dataloaders` forwards.

    Declared here rather than beside :class:`~sckitflow.data._loader.Loader` so that typing a call site
    does not import the annbatch stack (~2s) that the loader module pulls in.

    Everything describing *which* observations a loader streams (``target_weights``,
    ``source_weights``) is derived by :meth:`~sckitflow.data.DataManager.get_dataloaders` and so is deliberately absent:
    these are the knobs that survive being passed through.
    """

    to: str | None
    """annbatch's batch backend. ``None`` (the default) keeps annbatch's native arrays -- numpy on the host,
    cupy on a GPU-resident read window -- which the loader then maps onto torch without copying."""

    dtype: torch.dtype | None
    """Torch dtype every emitted tensor is cast to. ``None`` leaves the streamed dtype alone."""

    device: str | None
    """Device the streamed batches must *already* be on -- an assertion, not a move (a mismatch raises
    rather than copying every batch). ``None`` skips the check."""

    seed: int
    """Seed for annbatch's sampling schedule."""

    n_iters: int | None
    """Batches one pass yields. ``None`` = one epoch over the targets."""

    batch_size: int
    """Rows per emitted batch."""

    chunk_size: int
    """annbatch read-slice size; ``1`` reads per row, ``>1`` requires leaf-contiguous runs."""

    preload_nchunks: int | None
    """Chunks per annbatch read window. ``None`` = ``batch_size // chunk_size``."""

    source_in_memory: bool
    """Materialize eligible sources once. Set False to stream from disk."""

    source_chunk_size: int
    """Source read size, independent of target chunks. Use one for in-memory sources."""

    source_preload_nchunks: int | None
    """Source chunks per read window."""

    preload_to_gpu: bool
    """Hand annbatch a GPU-resident read window, so batches arrive on the device rather than being
    copied there -- what ``device`` asserts, and on a GPU the only way to satisfy it (requires
    ``sckitflow[cupy-cuda12]`` or ``[cupy-cuda13]``: cupy, Linux/CUDA only)."""

    return_index: bool
    """Add ``{target,source}_row``, where each row sits in its AnnData, and with several AnnData
    ``{target,source}_dataset``, which one."""


class _RepresentationOptions(TypedDict, total=False):
    """Non-sampling fields accepted by the direct DataManager constructor."""

    target_sample_rep: Rep
    source_sample_rep: Rep | None
    conditions: dict[str, GroupConditionConfig | SourceConditionConfig | TargetConditionConfig]
    target_continuous_covs: Sequence[Rep] | None
    rep_lin: Rep | None
    source_rep_quad: Rep | None
    target_rep_quad: Rep | None


class DataManager:
    """Describe how to select populations, stream representations and encode conditions.

    Pass a DataManagerConfig or its keyword arguments. Direct construction defaults to A.X.
    """

    def __init__(
        self,
        config: DataManagerConfig | None = None,
        *,
        source: Source | None = None,
        source_group_by: Sequence[str | AdRef] = (),
        target_group_by: Sequence[str | AdRef] = (),
        match_on: Sequence[str | AdRef] = (),
        split_by: str | AdRef | None = None,
        **kwargs: Unpack[_RepresentationOptions],
    ) -> None:
        if config is not None and (
            len(kwargs)
            or source is not None
            or len(source_group_by)
            or len(target_group_by)
            or len(match_on)
            or split_by is not None
        ):
            raise TypeError("Pass a config or keyword arguments, not both.")
        if config is None:
            kwargs.setdefault("target_sample_rep", A.X)
            config = DataManagerConfig(
                source=source,
                source_group_by=source_group_by,
                target_group_by=target_group_by,
                match_on=match_on,
                split_by=split_by,
                **kwargs,
            )
        self.config = config
        self._split_by = config.split_by

        self._state_data_schema = StateDataSchema(sample_rep=config.target_sample_rep)
        self._coupling_data_schema = CouplingDataSchema(
            rep_lin=config.rep_lin,
            source_rep_quad=config.source_rep_quad,
            target_rep_quad=config.target_rep_quad,
        )
        self._target_data_schema = ResponseDataSchema(continuous_covs=config.target_continuous_covs)

        self._groups: dict[str, GroupConditionConfig] = {}
        self._obs: dict[str, dict[str, Rep]] = {"source": {}, "target": {}}
        self._columns: dict[str, tuple[str, SourceConditionConfig | TargetConditionConfig]] = {}
        for name, condition in config.conditions.items():
            if isinstance(condition, GroupConditionConfig):
                self._groups[name] = condition
                continue
            side = "source" if isinstance(condition, SourceConditionConfig) else "target"
            if is_obs_column(condition.ref):
                self._columns[name] = (side, condition)
                self._obs[side][name] = _encoded(name)
            else:
                self._obs[side][name] = condition.ref

    @property
    def _loader_schema(self) -> dict[str, Any]:
        """Everything a loader reads off this schema -- handed over once, at construction.

        The loaders take this, not a ``DataManager``: what they need is the state rep, the covariates to stream,
        and how to encode a group (the only per-group question left at batch time).
        Nothing about eligibility -- :meth:`get_dataloaders` / :meth:`get_eval_loader` have
        already turned those into weights by the time a loader exists.
        """
        return {
            "group_cols": self.target_group_cols,
            "match_on": self.config.match_on,
            "group_conditions": self._groups,
            "target_sample_rep": self._state_data_schema.sample_rep,
            "source_sample_rep": self.config.source_sample_rep,
            "response_covs": self._target_data_schema.continuous_covs,
            "target_obs_conditions": self._obs["target"],
            "source_obs_conditions": self._obs["source"],
        }

    @property
    def _training_loader_schema(self) -> dict[str, Any]:
        """Only training batches carry coupling representations."""
        return {
            **self._loader_schema,
            "coupling_schema": self._coupling_data_schema,
        }

    def get_data_dimensionalities(
        self,
        adata: AnnDataLike,
    ) -> DataDimensions:
        """Size each representation in the files that supply it and encode one group to infer widths.

        :param adata: The annotated data object(s) which to extract the dimensionalities from.
        :type adata: class: `AnnData | Sequence[AnnData]`
        """
        selection = self._selection(adata)
        parts, roles = selection.adatas, selection.roles
        cfg = self.config
        own_space = cfg.source_sample_rep is not None
        sources = [i for i, r in enumerate(roles) if r[0]]
        targets = [i for i, r in enumerate(roles) if r[1]]
        state = [i for i, r in enumerate(roles) if r[1] or not own_space]
        if len(state) == 0:
            raise ValueError(
                "None of the AnnData holds target cells, so the targets' state space (`target_sample_rep`) is unknown. "
                "Pass data holding target cells as well."
            )

        def width(ref: Rep, files: list[int], field: str) -> int | None:
            widths = {}
            for i in files:
                if not ref.isin(parts[i]):
                    raise KeyError(f"AnnData {i} lacks {ref} (`{field}`), which its cells read.")
                widths[i] = int(parts[i][ref].shape[1])
            if len(set(widths.values())) > 1:
                hint = {
                    "rep_lin": " It compares sources with targets directly; use an embedding both sides share, or "
                    "match across spaces with the quadratic terms alone.",
                    "target_sample_rep": " If the sources have their own state on purpose, name it with "
                    "`source_sample_rep`.",
                }.get(field, "")
                raise ValueError(
                    f"`{field}` ({ref}) has different widths across the AnnData reading it: "
                    + ", ".join(f"AnnData {i}: {w}" for i, w in widths.items())
                    + f". It needs one width in every file that reads it; align the files to it.{hint}"
                )
            return next(iter(widths.values()), None)

        # The targets' state: one width and feature names in every file reading it.
        state_dim = width(cfg.target_sample_rep, state, "target_sample_rep")
        names = {}
        for i in state:
            if isinstance(cfg.target_sample_rep, MultiAcc):
                names[i] = pd.Index([f"{cfg.target_sample_rep.k}_{j}" for j in range(state_dim)])
            elif state_dim == parts[i].n_vars:
                names[i] = parts[i].var_names
            else:
                names[i] = pd.Index([f"feature_{j}" for j in range(state_dim)])
        first = state[0]
        for i, n in names.items():
            if not n.equals(names[first]):
                raise ValueError(
                    f"AnnData {i} and AnnData {first} differ in their state (`target_sample_rep`): the same width but "
                    "different feature names. The state is one space; align the files to it. If the sources have "
                    "their own state on purpose, name it with `source_sample_rep`."
                )

        lin = width(cfg.rep_lin, list(range(len(parts))), "rep_lin") if cfg.rep_lin is not None else None
        group_dims = {}
        if len(self._groups) > 0:
            if len(selection.target_keys) > 0:
                representative = selection.targets.project(selection.target_keys[0])
                leaf = pd.DataFrame([representative], columns=self.target_group_cols)
            else:
                # A source-only input can still supply condition widths at prediction time.
                leaf = parts[0].obs.iloc[:1].reindex(columns=self.target_group_cols)
            group_dims = {
                name: int(condition.encode(name, leaf, parts[0].uns).shape[-1])
                for name, condition in self._groups.items()
            }
        return DataDimensions(
            state_dim=state_dim,
            feature_names=names[first],
            condition_reps_dims=group_dims,
            condition_continuous_dims={
                name: width(ref, files, f"conditions[{name!r}]")
                for side, files in (("target", targets), ("source", sources))
                for name, ref in self._obs[side].items()
            },
            response_reps_dims={},
            response_continuous_dims={
                rep_key(c): width(c, targets, "target_continuous_covs") for c in (cfg.target_continuous_covs or ())
            },
            source_lin_dim=lin,
            source_quad_dim=width(cfg.source_rep_quad, sources, "source_rep_quad")
            if cfg.source_rep_quad is not None
            else None,
            target_lin_dim=lin,
            target_quad_dim=width(cfg.target_rep_quad, targets, "target_rep_quad")
            if cfg.target_rep_quad is not None
            else None,
            source_state_dim=width(cfg.source_sample_rep, sources, "source_sample_rep") if own_space else None,
        )

    def _selection(
        self,
        adata: AnnDataLike,
        source: Source | None = None,
        *,
        use_split: bool = False,
    ) -> _Selection:
        """Determine roles per file before reading any side-specific columns."""
        selector = self.config.source if source is None else normalize_source(source)
        values = selector_values(selector)
        split_by = self._split_by if use_split else None
        sources = Population(self.source_group_cols, values, split_by, is_source=True)
        targets = Population(self.target_group_cols, values, split_by, is_source=False)
        adatas = as_adatas(adata)
        source_partitions, target_partitions = [], []
        needs: dict[str, set] = {}
        reads: list[dict[str, np.ndarray]] = [{} for _ in adatas]
        for i, part in enumerate(adatas):
            for col in values:
                series = part.obs[col]
                if series.isna().any():
                    raise ValueError(f"Missing source selector values in {col!r}")
                if isinstance(selector, str) and not pd.api.types.is_bool_dtype(series):
                    raise TypeError(f"source={selector!r} requires a boolean column.")
            if len(values):
                unique = part.obs.loc[:, list(values)].drop_duplicates()
                matches = unique.eq(values).all(axis=1)
                has_source, has_target = bool(matches.any()), bool((~matches).any())
            else:
                has_source, has_target = False, part.n_obs > 0
            source_partitions.append(sources.keys(part) if has_source else [])
            target_partitions.append(targets.keys(part) if has_target else [])
            if not self._columns:
                continue
            source_rows = (
                part.obs.loc[:, list(values)].eq(values).all(axis=1).to_numpy(dtype=bool)
                if len(values)
                else np.zeros(part.n_obs, dtype=bool)
            )
            for name, (side, condition) in self._columns.items():
                mask = source_rows if side == "source" else ~source_rows
                if not mask.any():
                    continue
                col = condition.ref.idx
                if col not in part.obs:
                    raise KeyError(f"AnnData {i} lacks A.obs[{col!r}] (`conditions[{name!r}]`), which its cells read.")
                if _encoded(name).k in part.obsm:
                    raise ValueError(
                        f"AnnData {i} already has {_encoded(name)} needed by conditions[{name!r}]. Rename the condition or array."
                    )
                reads[i][name] = mask
                if isinstance(key := condition.encoding, str):
                    needs.setdefault(key, set()).update(part.obs[col][mask].dropna())
        if self._obs["source"] and not any(source_partitions):
            raise ValueError("Unpaired prediction or training has no source cells for SourceConditionConfig.")
        for condition in self._groups.values():
            if isinstance(key := condition.encoding, str):
                used = needs.setdefault(key, set())
                for col in condition.columns:
                    j = targets.columns.index(col)
                    used.update(row[j] for keys in target_partitions for row in keys if not condition.is_empty(row[j]))
        tables: dict[str, dict] = {}
        for key, used in needs.items():
            table, owner = {}, {}
            for i, part in enumerate(adatas):
                stored = part.uns.get(key, {})
                if isinstance(stored, pd.DataFrame):
                    if not stored.index.is_unique:
                        raise ValueError(f".uns[{key!r}] has duplicate row labels in AnnData {i}.")
                    if not all(pd.api.types.is_numeric_dtype(d) for d in stored.dtypes):
                        raise TypeError(f".uns[{key!r}] has columns that are not numbers in AnnData {i}.")
                    entries = zip(stored.index, stored.to_numpy(), strict=True)
                else:
                    entries = stored.items()
                for value, vector in entries:
                    if value in table and not np.array_equal(table[value], vector):
                        raise ValueError(f".uns[{key!r}][{value!r}] differs between AnnData {owner[value]} and {i}.")
                    table.setdefault(value, vector)
                    owner.setdefault(value, i)
            if not table:
                raise KeyError(f"no AnnData has .uns[{key!r}], which the schema reads.")
            if missing := sorted(str(v) for v in used if v not in table):
                raise KeyError(f".uns[{key!r}] has no entry for {missing}.")
            tables[key] = table
        parts = []
        for i, part in enumerate(adatas):
            if not tables and not reads[i]:
                parts.append(part)
                continue
            local = copy.copy(part)
            local.uns = {**part.uns, **tables}
            encoded = {}
            for name, mask in reads[i].items():
                _, condition = self._columns[name]
                values = condition.encode(name, part.obs[condition.ref.idx][mask], local.uns)
                if not mask.all():
                    aligned = np.zeros((part.n_obs, values.shape[1]), dtype=values.dtype)
                    aligned[mask] = values
                    values = aligned
                encoded[_encoded(name).k] = values
            if encoded:
                local.obsm = {**part.obsm, **encoded}
            parts.append(local)
        return _Selection(parts, sources, targets, source_partitions, target_partitions)

    def get_required_fields(self) -> list[Rep | AdRef | ItemAcc]:
        """The :mod:`anndata.acc` references this schema reads, ``.uns`` tables included, e.g. for ``boundannbatch.open_adata(path, *refs)``."""
        cfg = self.config
        state = self._state_data_schema.sample_rep
        coupling = self._coupling_data_schema
        refs = dict.fromkeys((state, cfg.source_sample_rep or state))
        refs.update(dict.fromkeys([*coupling.source_terms.values(), *coupling.target_terms.values()]))
        refs.update(dict.fromkeys(c.ref for c in cfg.conditions.values() if not isinstance(c, GroupConditionConfig)))
        refs.update(dict.fromkeys(self._target_data_schema.continuous_covs))
        cols = {*self.target_partition_cols, *self.source_partition_cols}
        uns = sorted({c.encoding for c in cfg.conditions.values() if isinstance(c.encoding, str)})
        return [*refs, *(A.obs[c] for c in sorted(cols)), *(A.uns[k] for k in uns)]

    def get_feature_names(self, adata: AnnDataLike) -> pd.Index:
        """Registers the feature names from the input data according to the current schema.

        :param adata: The annotated data object(s) which to extract the feature names from.
        :type adata: class: `AnnData | Sequence[AnnData]`
        """
        return self.get_data_dimensionalities(adata).feature_names

    def get_dataloaders(
        self,
        adata: AnnDataLike,
        **loader_kwargs: Unpack[LoaderKwargs],
    ) -> dict[str, Loader]:
        """Build one loader per named split on either side. Rows marked ``all`` are shared."""
        for key in self._training_loader_schema:
            if key in loader_kwargs:
                raise TypeError(
                    f"{key} is owned by the schema, not per call: it is built from "
                    "`DataManagerConfig.rep_lin` / `source_rep_quad` / `target_rep_quad`. "
                    "Pass it there, not to `get_dataloaders`."
                )
        from sckitflow.data._loader import Loader

        adatas = as_adatas(adata)
        if self._split_by is not None:
            for i, part in enumerate(adatas):
                if self._split_by not in part.obs.columns:
                    raise KeyError(
                        f"split_by={self._split_by!r} was declared on this DataManager but is not in the .obs of "
                        f"AnnData {i} (columns: {list(part.obs.columns)}). Write the split column first."
                    )
        # Guard the previous default (`split_by="split"`), so
        # data that carries a split cannot be trained on wholesale just because the schema forgot to say so.
        elif any(_DEFAULT_SPLIT_KEY in part.obs.columns for part in adatas):
            raise ValueError(
                f"adata.obs has a {_DEFAULT_SPLIT_KEY!r} column but this DataManager declares no "
                "`split_by`, so every observation -- held-out ones included -- would train. "
                f"Declare `split_by={_DEFAULT_SPLIT_KEY!r}` to use it, or drop the column to train on all."
            )
        sel = self._selection(adatas, use_split=True)
        return {
            name: Loader(
                sel.adatas,
                **self._training_loader_schema,
                **sel.loader_args(name, self.config.match_on),
                **loader_kwargs,
            )
            for name in sel.splits
        }

    def get_eval_loader(
        self,
        adata: AnnDataLike,
        *,
        max_per_group: int | None = None,
        require_target_state: bool = True,
        source: Source | None = None,
        split: str | None = None,
        subsample: str = "head",
        to: str | None = None,
        dtype: torch.dtype | None = None,
        device: str | None = None,
        seed: int = 0,
    ) -> EvalLoader:
        """Build a deterministic, per-group :class:`~sckitflow.data._loader.EvalLoader` for prediction.

        Walk each target group once, pooling its matching sources.
        Pass ``split`` to apply the same eligibility rules as training, or omit it
        to predict on the supplied data as a whole.

        :param adata: The annotated data object to predict over, or several read as one dataset.
        :type adata: class: `AnnData | Sequence[AnnData]`

        :param max_per_group: Per-group cap on observations: ``None`` = all, ``N`` = at most N, ``1`` =
            predict-once-per-condition (dedup). Defaults to ``None``.
        :type max_per_group: class: `int | None`

        :param require_target_state: Whether a target state representation is read from ``adata``. Set to
            ``False`` for metadata-only prediction (``StepData["target_state"]`` is ``None``). Defaults to ``True``.
        :type require_target_state: class: `bool`

        :param source: Override the source selector. An empty mapping requests unpaired prediction.
        :param split: Select one named split, including shared rows.

        :param subsample: How ``max_per_group`` picks observations: ``"head"`` or ``"random"``.
        :type subsample: class: `str`

        :param dtype: Torch dtype every emitted tensor is cast to; ``None`` leaves them as streamed.
        :type dtype: class: `torch.dtype | None`

        :param device: torch.types.Device every emitted tensor is moved to; ``None`` leaves them as streamed. Unlike
            training this moves rather than asserts -- the eval path reads rows directly, so its one copy per
            group is unavoidable.
        :type device: class: `str | None`
        """
        from sckitflow.data._loader import EvalLoader

        if split is not None and self._split_by is None:
            raise ValueError("Selecting a split requires split_by.")
        sel = self._selection(adata, source, use_split=split is not None)
        if split is not None and split not in sel.splits:
            raise ValueError(f"Unknown split {split!r}. Available: {sel.splits}")
        return EvalLoader(
            sel.adatas,
            **self._loader_schema,
            **sel.loader_args(split, self.config.match_on),
            require_target_state=require_target_state,
            max_per_group=max_per_group,
            subsample=subsample,
            to=to,
            dtype=dtype,
            device=device,
            seed=seed,
        )

    @property
    def source_group_cols(self) -> tuple[str, ...]:
        """Source sampling groups, including matching columns."""
        return tuple(dict.fromkeys((*self.config.match_on, *self.config.source_group_by)))

    @property
    def target_group_cols(self) -> tuple[str, ...]:
        """Target sampling groups, including matching columns."""
        return tuple(dict.fromkeys((*self.config.match_on, *self.config.target_group_by)))

    @property
    def source_partition_cols(self) -> tuple[str, ...]:
        """Physical source weight keys."""
        return Population(
            self.source_group_cols, selector_values(self.config.source), self._split_by, is_source=True
        ).columns

    @property
    def target_partition_cols(self) -> tuple[str, ...]:
        """Physical target weight keys."""
        return Population(
            self.target_group_cols, selector_values(self.config.source), self._split_by, is_source=False
        ).columns

    @property
    def state_data_schema(self) -> StateDataSchema:
        """Exposes the state data schema."""
        return self._state_data_schema

    @property
    def coupling_data_schema(self) -> CouplingDataSchema:
        """Exposes the coupling data schema."""
        return self._coupling_data_schema

    @property
    def target_data_schema(self) -> ResponseDataSchema:
        """Exposes the target data schema."""
        return self._target_data_schema


@component("sckitflow.data_manager")
class DataManagerConfig(ComponentConfig):
    """The schema :class:`~sckitflow.data.DataManager` is built from; portable, so it travels inside a run's spec.

    Sampling (``source``, ``source_group_by``, ``target_group_by``, ``match_on``) decides which cells form a batch and which sources a
    target draws. Each entry in ``conditions`` gives a model input its name, scope and representation.
    """

    target_sample_rep: RepField
    """Required. The targets' state rep, the space the flow lives in. One of ``A.X``, ``A.layers[k]`` or ``A.obsm[k]``; in a
    spec its JSON list, e.g. ``["obsm", "pca"]`` (``["layers", null]`` for ``A.X``). The sources read it too unless ``source_sample_rep`` is set."""

    source_sample_rep: RepField | None = None
    """The sources' own state rep (a reference, as ``target_sample_rep``), e.g. ATAC controls
    flowing into RNA targets. The files holding sources need only it, the files holding targets only
    ``target_sample_rep``; any width. A flow cannot start from it, so it needs ``generate_from_noise=True`` and a
    source encoder (as GENOT). ``None``: the sources' state is ``target_sample_rep`` too."""

    source: str | dict[str, SourceValue] | None = None
    """Boolean column (e.g. ``A.obs["is_control"]``) or equality selector. Remaining cells are targets."""

    @field_validator("source", mode="before")
    @classmethod
    def _normalize_source(cls, value: Source | None) -> str | dict[str, SourceValue] | None:
        return normalize_source(value)

    source_group_by: tuple[ObsColumn, ...] = ()
    """Additional columns separating source groups."""

    target_group_by: tuple[ObsColumn, ...] = ()
    """Additional columns separating target groups."""

    match_on: tuple[ObsColumn, ...] = ()
    """Group both sides by these columns and match equal values."""

    conditions: dict[str, GroupConditionConfig | SourceConditionConfig | TargetConditionConfig] = Field(
        default_factory=dict
    )
    """Named model inputs. GroupConditionConfig encodes a set of group columns once per batch.
    SourceConditionConfig and TargetConditionConfig read an array or encode an .obs column per cell."""

    split_by: ObsColumn | None = None
    """The `.obs` column holding the split labels, written before the data reaches a run (e.g. by a
    pipeline step). Its presence is checked when loaders are built. ``None``
    means there is no split and every non-control group trains."""

    target_continuous_covs: tuple[RepField, ...] | None = None
    """Continuous target (response) covariates, array references keyed by their array key ``k``; carried with the
    targets, not read by the model."""

    rep_lin: RepField | None = None
    """The linear coupling representation (a reference, as ``target_sample_rep``), holding the
    features source and target share; used when matching distributions over partially incomparable states.
    ``None``: no linear term."""

    source_rep_quad: RepField | None = None
    """The quadratic coupling representation of the sources (a reference), holding the features
    only the source space has; used when matching distributions over incomparable spaces."""

    target_rep_quad: RepField | None = None
    """The quadratic coupling representation of the targets (a reference), holding the features
    only the target space has; used when matching distributions over incomparable spaces."""

    @field_validator("target_continuous_covs")
    @classmethod
    def _unique_keys(cls, refs: tuple[Rep, ...] | None) -> tuple[Rep, ...] | None:
        keys = [rep_key(r) for r in refs or ()]
        if dups := sorted({k for k in keys if keys.count(k) > 1}):
            raise ValueError(f"continuous covariates are keyed by their array key, and {dups} name several.")
        return refs

    @model_validator(mode="after")
    def _consistent(self) -> DataManagerConfig:
        cols = [col for c in self.conditions.values() if isinstance(c, GroupConditionConfig) for col in c.columns]
        if outside := sorted(set(cols) - set(self.target_group_by) - set(self.match_on)):
            raise ValueError(f"`conditions` reads {outside}, which are not in target_group_by or match_on.")
        if self.split_by is not None and self.split_by in (
            *self.match_on,
            *self.source_group_by,
            *self.target_group_by,
            *selector_values(self.source),
        ):
            raise ValueError("split_by must be separate from grouping, matching and source selection.")
        if shared := sorted({col for col in cols if cols.count(col) > 1}):
            raise ValueError(f"{shared} are in several group conditions; a column is in one.")
        return self

    def build(self) -> DataManager:
        """The data manager."""
        return DataManager(self)
