from __future__ import annotations

import copy
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypedDict, Unpack

import numpy as np
import pandas as pd
from anndata import AnnData
from anndata.acc import A, AdRef, ItemAcc, MultiAcc
from boundannbatch import obs_columns
from modelbinder.registry import ComponentConfig, component
from pydantic import field_validator, model_validator

if TYPE_CHECKING:
    import torch

    from sckitflow.data._loader import EvalLoader, Loader

from sckitflow.data._conditions import encode, encode_group
from sckitflow.data._dims import DataDimensions
from sckitflow.data._group_encoders import GroupEncoderConfig
from sckitflow.data._utils import (
    AnnDataLike,
    ObsConditionField,
    Rep,
    RepField,
    as_adatas,
    is_obs_column,
    rep_key,
    with_derived_obs_stacked,
)
from sckitflow.data.schemas import CouplingDataSchema, ResponseDataSchema, StateDataSchema

__all__ = ["DataManagerConfig", "LoaderKwargs", "DataManager"]


# The conventional split column name -- only used to catch an adata that carries a split the
# schema never declared (see `DataManager._resolve_split`).
_DEFAULT_SPLIT_KEY = "split"

# The derived `.obs` column carrying the pair id behind `pairs`, a workaround: boundannbatch matches a linked stream
# to the primary only by value equality on a shared column, so explicit {source: target} pairs need both groups of a
# pair to carry one shared value. It is written to a *shallow copy* of the caller's AnnData (`with_derived_obs`), never
# their object. It and `_pair_*` can go once boundannbatch maps a link's groups to the primary's explicitly.
_PAIR_KEY = "_sckitflow_pair"


def _encoded(name: str) -> Rep:
    """Where an ``.obs`` column condition's per-row encoding is held: an ``obsm`` array of the parts' shallow copies."""
    return A.obsm[f"_sckitflow_{name}"]


class _Selection(NamedTuple):
    """What to stream and how to weight it, per unique group combination. See :meth:`DataManager._selection`.

    ``keys[i]`` is combination ``i``'s annbatch weight key -- its group values, plus the pair id under fixed
    matching -- and ``extras[i]`` the ``extra_cols`` values (e.g. the split) that prefix it on the primary.
    """

    adatas: list[AnnData]
    pair_key: str | None
    extras: list[tuple]
    keys: list[tuple]
    is_source: np.ndarray
    is_target: np.ndarray


class LoaderKwargs(TypedDict, total=False):
    """The :class:`~sckitflow.data._loader.Loader` options :meth:`~sckitflow.data.DataManager.get_dataloaders` forwards.

    Declared here rather than beside :class:`~sckitflow.data._loader.Loader` so that typing a call site
    does not import the annbatch stack (~2s) that the loader module pulls in.

    Everything describing *which* observations a loader streams (``primary_weights``,
    ``control_weights``) is derived by :meth:`~sckitflow.data.DataManager.get_dataloaders` and so is deliberately absent:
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
    """Batches one pass yields. ``None`` = one epoch over the primary."""

    batch_size: int
    """Rows per emitted batch."""

    chunk_size: int
    """annbatch read-slice size; ``1`` reads per row, ``>1`` requires leaf-contiguous runs."""

    preload_nchunks: int | None
    """Chunks per annbatch read window. ``None`` = ``batch_size // chunk_size``."""

    preload_to_gpu: bool
    """Hand annbatch a GPU-resident read window, so batches arrive on the device rather than being
    copied there -- what ``device`` asserts, and on a GPU the only way to satisfy it (requires
    ``sckitflow[cupy-cuda12]`` or ``[cupy-cuda13]``: cupy, Linux/CUDA only)."""

    return_index: bool
    """Add ``{target,source}_row``, where each row sits in its AnnData, and with several AnnData
    ``{target,source}_dataset``, which one."""


class DataManager:
    """The schema: everything sckitflow needs to know about an ``AnnData`` before it can read one.

    Its job is to answer, from configuration alone, three questions a batch cannot answer for itself --
    **what** each observation's state and covariates are (``target_sample_rep`` / ``source_sample_rep``, ``conditions``, ``groups``, the
    ``*_covs``), **which observations flow into which** (``control``, or ``pairs`` for fixed
    pairs), and **which observations are held out** (the ``split_by`` column). The loaders then read only what
    the schema declared.

    Two boundaries follow from that, and both are enforced rather than documented-and-hoped:

    **One owner per question.** Anything the schema declares is declared once, here, not re-passed per call:
    :meth:`get_dataloaders` takes no ``split_by``, and the split has exactly one source -- a ``split_by``
    column it requires to be present. The split itself is an experiment's decision, made before the data
    reaches a run (e.g. by a pipeline step writing the column). A declared column
    that is missing raises, and an *undeclared* ``"split"`` column raises rather than
    quietly training on held-out observations. Only inference-time overrides are per call
    (:meth:`get_eval_loader`'s ``control`` / ``pairs``), because predicting over
    different controls than were registered is the point of them.

    **Derived columns never touch the caller's object.** The ``pairs`` pair id is sckitflow's own
    bookkeeping, but they have to live in ``.obs`` because that is where annbatch reads
    grouping from. It is written to a shallow copy that shares ``X`` / ``obsm`` / ``uns``
    (:func:`~sckitflow.data._utils.with_derived_obs`), so nothing is duplicated and the caller's AnnData
    gains no columns it did not ask for -- which also keeps a *view* from being silently materialized.

    Built from a :class:`DataManagerConfig`; see it for the individual options.
    """

    def __init__(self, config: DataManagerConfig) -> None:
        """Initializes the object.

        :param config: The schema; it names at least the state rep (``target_sample_rep``).
        """
        self.config = config
        self._control = config.control
        self._pairs = dict(config.pairs) if config.pairs else None

        self._split_by = config.split_by

        self._state_data_schema = StateDataSchema(sample_rep=config.target_sample_rep)
        self._coupling_data_schema = CouplingDataSchema(
            rep_lin=config.rep_lin,
            source_rep_quad=config.source_rep_quad,
            target_rep_quad=config.target_rep_quad,
        )
        self._target_data_schema = ResponseDataSchema(continuous_covs=config.target_continuous_covs)

    def _obs_conditions(self, side: Literal["target", "source"]) -> dict[str, Rep]:
        """``{name: array}`` of a side's obs conditions, an ``.obs`` column's being its per-row encoding."""
        conditions = (
            self.config.target_obs_conditions if side == "target" else self.config.source_obs_conditions
        ) or {}
        return {name: _encoded(name) if is_obs_column(ref) else ref for name, ref in conditions.items()}

    @property
    def _loader_schema(self) -> dict[str, Any]:
        """Everything a loader reads off this schema -- handed over once, at construction.

        The loaders take this, not a ``DataManager``: what they need is the state rep, the covariates to stream,
        and how to encode a group (the only per-group question left at batch time).
        Nothing about splits, controls or pairs -- :meth:`get_dataloaders` / :meth:`get_eval_loader` have
        already turned those into weights by the time a loader exists.
        """
        return {
            "group_cols": self.group_cols,
            "match_on": self.config.match_on,
            "group_conditions": self.config.group_conditions or {},
            "encodings": self.config.encodings or {},
            "target_sample_rep": self._state_data_schema.sample_rep,
            "source_sample_rep": self.config.source_sample_rep,
            "response_covs": self._target_data_schema.continuous_covs,
            "target_obs_conditions": self._obs_conditions("target"),
            "source_obs_conditions": self._obs_conditions("source"),
        }

    @property
    def _training_loader_schema(self) -> dict[str, Any]:
        """Everything a *training* loader reads off this schema -- :attr:`_loader_schema`, plus coupling.

        Coupling is a training-time concern: it aligns source and target populations during the fit, and
        has nothing to align against at prediction or validation. It is therefore kept out of the shared
        :attr:`_loader_schema` (which :meth:`get_eval_loader` spreads) and added here for
        :meth:`get_dataloaders` alone.

        The split is the one place the asymmetry is *observable*: same schema, different dict, different
        loader. Keeping the two properties adjacent makes that visible at review time -- the temptation to
        fold coupling back into :attr:`_loader_schema` ("it's just one more key") is exactly what this
        separation exists to prevent.
        """
        return {
            **self._loader_schema,
            "coupling_schema": self._coupling_data_schema,
            "control": self._control,
        }

    def _get_feature_names(
        self,
        adata: AnnData,
        n_features: int,
    ) -> pd.Index:
        """Determines feature names based on the state representation used."""
        sample_rep = self._state_data_schema.sample_rep

        # An obsm rep has no var names of its own: "<key>_0", "<key>_1", ...
        if isinstance(sample_rep, MultiAcc):
            return pd.Index([f"{sample_rep.k}_{i}" for i in range(n_features)])

        # X or a layer: the original var_names, if the number of features matches.
        if n_features == adata.shape[-1]:
            return adata.var_names

        # Last resort: generic feature names.
        return pd.Index([f"feature_{i}" for i in range(n_features)])

    def get_data_dimensionalities(
        self,
        adata: AnnDataLike,
    ) -> DataDimensions:
        """The dimensions the schema reads from ``adata``, from the reps' shapes: nothing is loaded.

        Several AnnData are read as one dataset (see :meth:`_parts`), each sized only on the reps its cells read
        (see :meth:`_dims_from_shapes`).

        :param adata: The annotated data object(s) which to extract the dimensionalities from.
        :type adata: class: `AnnData | Sequence[AnnData]`
        """
        parts = self._parts(adata)
        return self._dims_from_shapes(parts, self._roles(parts))

    def _dims_from_shapes(self, parts: list[AnnData], roles: list[tuple[bool, bool]]) -> DataDimensions:
        """The dimensions from the reps' shapes and one group's encodings: nothing is read into memory.

        Each rep is sized in the files whose cells read it -- the targets' state, quadratic rep and covariates where
        the targets are, the sources' where the sources are, the linear coupling term everywhere -- and must have one
        width across them. The condition and group encodings are sized by encoding one group the way the loaders do.
        """
        cfg = self.config
        own_space = cfg.source_sample_rep is not None
        holding = {
            "sources": [i for i, r in enumerate(roles) if r[0]],
            "targets": [i for i, r in enumerate(roles) if r[1]],
            "all": list(range(len(parts))),
            "state": [i for i, r in enumerate(roles) if r[1] or not own_space],
        }
        if not holding["state"]:
            raise ValueError(
                "None of the AnnData holds target cells, so the targets' state space (`target_sample_rep`) is unknown. "
                "Pass data holding target cells as well."
            )

        def width(ref: Rep, files: str, field: str) -> int | None:
            widths = {}
            for i in holding[files]:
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
        state_dim = width(cfg.target_sample_rep, "state", "target_sample_rep")
        names = {i: self._get_feature_names(parts[i], state_dim) for i in holding["state"]}
        first = holding["state"][0]
        for i, n in names.items():
            if not n.equals(names[first]):
                raise ValueError(
                    f"AnnData {i} and AnnData {first} differ in their state (`target_sample_rep`): the same width but "
                    "different feature names. The state is one space; align the files to it. If the sources have "
                    "their own state on purpose, name it with `source_sample_rep`."
                )

        lin = width(cfg.rep_lin, "all", "rep_lin") if cfg.rep_lin is not None else None
        return DataDimensions(
            state_dim=state_dim,
            feature_names=names[first],
            condition_reps_dims=self._encoding_widths(parts, roles),
            condition_continuous_dims={
                name: width(ref, f"{side}s", f"{side}_obs_conditions[{name!r}]")
                for side in ("target", "source")
                for name, ref in self._obs_conditions(side).items()
            },
            response_reps_dims={},
            response_continuous_dims={
                rep_key(c): width(c, "targets", "target_continuous_covs") for c in (cfg.target_continuous_covs or ())
            },
            source_lin_dim=lin,
            source_quad_dim=width(cfg.source_rep_quad, "sources", "source_rep_quad")
            if cfg.source_rep_quad is not None
            else None,
            target_lin_dim=lin,
            target_quad_dim=width(cfg.target_rep_quad, "targets", "target_rep_quad")
            if cfg.target_rep_quad is not None
            else None,
            source_state_dim=width(cfg.source_sample_rep, "sources", "source_sample_rep") if own_space else None,
        )

    def _encoding_widths(self, parts: list[AnnData], roles: list[tuple[bool, bool]]) -> dict[str, int]:
        """The group conditions' encoding widths, from encoding one target group as the loaders do."""
        if not self.config.group_conditions:
            return {}
        obs = obs_columns([p for p, r in zip(parts, roles, strict=True) if r[1]] or parts, list(self.group_cols))
        leaf = obs.iloc[[0]].reset_index(drop=True)
        encoded = encode_group(
            leaf, self.config.group_conditions, self.config.encodings or {}, parts[0].uns, self._control or {}
        )
        return {name: int(v.shape[-1]) for name, v in encoded.items()}

    def _roles(self, parts: list[AnnData]) -> list[tuple[bool, bool]]:
        """Per AnnData, whether it holds sources and whether it holds targets."""
        return [(bool(src.any()), bool(tgt.any())) for src, tgt in self._row_roles(parts)]

    def _row_roles(
        self, parts: list[AnnData], control: dict[str, str] | None = None, pairs: Mapping[tuple, tuple] | None = None
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Source and target masks in each part's original row order. Unpaired groups may belong to neither."""
        pairs = self._pairs if pairs is None else pairs
        if not pairs:
            sources = [self._is_control(part.obs, control) for part in parts]
            return [(src, ~src) for src in sources]
        # Validate the explicit pairs just as the loaders do.
        self._selection(parts, control=control, pairs=pairs)
        roles = []
        for part in parts:
            leaves = pd.MultiIndex.from_frame(obs_columns(part, list(self.group_cols)))
            roles.append((leaves.isin(list(pairs)), leaves.isin(list(pairs.values()))))
        return roles

    def _parts(
        self, adata: AnnDataLike, control: dict[str, str] | None = None, pairs: Mapping[tuple, tuple] | None = None
    ) -> list[AnnData]:
        """``adata`` as a list read as one dataset, each part with the ``.uns`` tables and per-row encodings it reads.

        A table may live in any of the parts: its entries are merged across them, so a part holding only
        controls need not repeat the condition tables. An entry in several parts must be the same in each.

        A table needs an entry for every value it encodes. A group condition's slot holding its column's control
        value (``control``, by default the schema's) is empty: it leaves the set when a group is encoded, so the
        control value needs no entry, and a control, whose every slot is empty, encodes as the empty set. The parts
        are shallow copies; the caller's AnnData are untouched.
        """
        adatas = as_adatas(adata)
        cfg = self.config
        source_cols = cfg.obs_column_conditions("source")
        target_cols = cfg.obs_column_conditions("target")
        roles = self._row_roles(adatas, control, pairs) if source_cols or target_cols else []
        control = {col: str(v) for col, v in (control if control is not None else self._control or {}).items()}
        encodings = cfg.encodings or {}
        uniq = obs_columns(adatas, list(self.group_cols)).drop_duplicates() if self.group_cols else None
        needs: dict[str, set] = {}
        for name, cols in (cfg.group_conditions or {}).items():
            if isinstance(key := encodings[name], str):
                for col in cols:
                    needs.setdefault(key, set()).update(v for v in uniq[col] if str(v) != control.get(col))
        # Use the same rows for table validation and encoding, even when a part holds both sides.
        reads: list[list[tuple[str, str, str, np.ndarray]]] = [[] for _ in adatas]
        for i, (source, target) in enumerate(roles):
            obs = adatas[i].obs
            for side, cols, mask in (("source", source_cols, source), ("target", target_cols, target)):
                if not cols or not mask.any():
                    continue
                for name, col in cols.items():
                    if col not in obs:
                        raise KeyError(
                            f"AnnData {i} lacks A.obs[{col!r}] (`{side}_obs_conditions[{name!r}]`), which its cells read."
                        )
                    reads[i].append((side, name, col, mask))
                    if isinstance(key := encodings[name], str):
                        needs.setdefault(key, set()).update(obs[col][mask].dropna())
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
        if not tables and not roles:
            return adatas
        # an .obs column condition is encoded only where its side's cells are, and must be there
        parts = []
        for i, part in enumerate(adatas):
            local = copy.copy(part)
            local.uns = {**part.uns, **tables}
            encoded = {}
            for side, name, col, mask in reads[i]:
                values = self._encode_obs(part.obs[col][mask], f"{side}_obs_conditions", name, local.uns)
                if not mask.all():
                    aligned = np.zeros((part.n_obs, values.shape[1]), dtype=values.dtype)
                    aligned[mask] = values
                    values = aligned
                encoded[_encoded(name).k] = values
            if encoded:
                local.obsm = {**part.obsm, **encoded}
            parts.append(local)
        return parts

    def _encode_obs(self, values: pd.Series, field: str, name: str, uns: Mapping[str, Any]) -> np.ndarray:
        """An ``.obs`` column condition encoded per row, ``(n_obs, d)`` float32: each category once, then by code."""
        where = f"`{field}[{name!r}]` reads A.obs[{values.name!r}]"
        if pd.api.types.is_float_dtype(values):
            raise TypeError(
                f"{where}, which holds floats. An .obs column condition is a categorical; a continuous value per cell "
                "goes in an array, e.g. A.obsm[...]."
            )
        if values.isna().any():
            raise ValueError(f"{where}, which has missing values.")
        codes, categories = pd.factorize(values)
        try:
            vectors = [
                encode(pd.DataFrame({"value": [c]}), {name: ("value",)}, self.config.encodings, uns)[name][0, 0]
                for c in categories
            ]
        except (KeyError, ValueError) as e:
            raise ValueError(f"{where}, which it cannot encode: {e}") from e
        return np.asarray(vectors, dtype=np.float32)[codes]

    def get_required_fields(self) -> list[Rep | AdRef | ItemAcc]:
        """The :mod:`anndata.acc` references this schema reads, ``.uns`` tables included, e.g. for ``boundannbatch.open_adata(path, *refs)``."""
        cfg = self.config
        state = self._state_data_schema.sample_rep
        coupling = self._coupling_data_schema
        refs = dict.fromkeys((state, cfg.source_sample_rep or state))
        refs.update(dict.fromkeys([*coupling.source_terms.values(), *coupling.target_terms.values()]))
        refs.update(
            dict.fromkeys([*(cfg.target_obs_conditions or {}).values(), *(cfg.source_obs_conditions or {}).values()])
        )
        refs.update(dict.fromkeys(self._target_data_schema.continuous_covs))
        cols = {*self.group_cols, *([self._split_by] if self._split_by is not None else [])}
        uns = sorted({key for key in (cfg.encodings or {}).values() if isinstance(key, str)})
        return [*refs, *(A.obs[c] for c in sorted(cols)), *(A.uns[k] for k in uns)]

    def get_feature_names(self, adata: AnnDataLike) -> pd.Index:
        """Registers the feature names from the input data according to the current schema.

        :param adata: The annotated data object(s) which to extract the feature names from.
        :type adata: class: `AnnData | Sequence[AnnData]`
        """
        return self.get_data_dimensionalities(adata).feature_names

    def _is_control(self, uniq: pd.DataFrame, control: dict[str, str] | None) -> np.ndarray:
        """Which rows of ``uniq`` are controls: those holding every column's control value."""
        control = control if control is not None else self._control
        if not control:
            return np.zeros(len(uniq), dtype=bool)
        return np.logical_and.reduce([uniq[col].astype(str).to_numpy() == str(val) for col, val in control.items()])

    def _pair_ids(self, pairs: Mapping[tuple, tuple]) -> dict[tuple, str]:
        """``{group combination: pair id}`` -- one id shared by a source group and its matched target.

        A group holds exactly one id, which rules out a group being in two pairs: a chain (``a -> b``,
        ``b -> c``) or two sources for one target. Both are rejected here rather than silently resolving to
        whichever pair happened to be assigned last. See :data:`_PAIR_KEY` for why an id exists at all.
        """
        ids: dict[tuple, str] = {}
        for i, (source_key, target_key) in enumerate(pairs.items()):
            for key in (tuple(source_key), tuple(target_key)):
                if key in ids:
                    raise ValueError(
                        f"group key {key} appears in more than one entry of pairs; a group carries a "
                        "single pair id, so it can be the source or the target of exactly one pair."
                    )
                ids[key] = str(i)
        return ids

    def _pair_column(self, obs: pd.DataFrame, ids: dict[tuple, str]) -> pd.Categorical:
        """Per-obs pair id: its group's id, or ``""`` for a group in no pair (never matched, never streamed).

        Factorizes the group columns once (O(N) at C level) and looks the id up per *group*, so the per-obs
        mapping never runs python per row.
        """
        codes, uniques = pd.factorize(pd.MultiIndex.from_frame(obs.loc[:, list(self.group_cols)]))
        lut = np.array([ids.get(tuple(key), "") for key in uniques], dtype=object)
        return pd.Categorical(lut[codes])

    @staticmethod
    def _assert_keys_present(keys: Collection[tuple], combos: Collection[tuple], side: str) -> None:
        """Every ``pairs`` key must name a group combination that actually exists."""
        present = set(combos)
        missing = sorted(str(key) for key in keys if key not in present)
        if missing:
            raise KeyError(
                f"pairs {side} keys not found among the group combinations present: {missing}. Keys are "
                "tuples of `group_cols` values, in that order."
            )

    def _selection(
        self,
        adatas: list[AnnData],
        *,
        extra_cols: Collection[str] = (),
        control: dict[str, str] | None = None,
        pairs: Mapping[tuple, tuple] | None = None,
    ) -> _Selection:
        """Which unique combinations annbatch streams as targets, which as sources, and under what weight key.

        Two matching modes, one shape. ``control`` marks sources by their condition value, and a
        target's source is whatever shares its group columns. ``pairs`` names the pairs outright; each
        gets a pair id (:meth:`_pair_ids`) written to a derived column -- on a **shallow copy**, so the
        caller's AnnData is never touched -- which becomes both the trailing element of every weight key and
        the column the control link matches on.
        """
        obs = obs_columns(adatas, [*extra_cols, *self.group_cols])
        uniq = obs.drop_duplicates()
        combos = [tuple(row) for row in uniq.loc[:, list(self.group_cols)].to_numpy()]
        extras = [tuple(row) for row in uniq.loc[:, list(extra_cols)].to_numpy()]

        pairs = self._pairs if pairs is None else pairs
        if not pairs:
            is_source = self._is_control(uniq, control)
            # Without named pairs, every non-control combination is a target.
            return _Selection(adatas, None, extras, combos, is_source, ~is_source)

        ids = self._pair_ids(pairs)
        sources = {tuple(key) for key in pairs}
        targets = {tuple(key) for key in pairs.values()}
        # An unknown key is a hard error: streaming nothing for it is how a typo becomes a training run.
        self._assert_keys_present(targets, combos, "target")
        self._assert_keys_present(sources, combos, "source")

        adatas = with_derived_obs_stacked(adatas, {_PAIR_KEY: self._pair_column(obs, ids)})
        return _Selection(
            adatas,
            _PAIR_KEY,
            extras,
            [(*combo, ids.get(combo, "")) for combo in combos],
            np.array([combo in sources for combo in combos], dtype=bool),
            np.array([combo in targets for combo in combos], dtype=bool),
        )

    def _resolve_split(self, adatas: list[AnnData]) -> tuple[list[AnnData], str | None]:
        """The adata to stream and the column to split it by.

        A declared ``split_by`` is only checked -- missing is an error, since silently training on everything
        is the one outcome nobody wants.
        """
        if self._split_by is not None:
            for i, adata in enumerate(adatas):
                if self._split_by not in adata.obs.columns:
                    raise KeyError(
                        f"split_by={self._split_by!r} was declared on this DataManager but is not in the .obs of "
                        f"AnnData {i} (columns: {list(adata.obs.columns)}). Write the split column first."
                    )
            return adatas, self._split_by
        # Neither declared: one loader over everything. Guard the previous default (`split_by="split"`), so
        # data that carries a split cannot be trained on wholesale just because the schema forgot to say so.
        if any(_DEFAULT_SPLIT_KEY in adata.obs.columns for adata in adatas):
            raise ValueError(
                f"adata.obs has a {_DEFAULT_SPLIT_KEY!r} column but this DataManager declares no "
                "`split_by`, so every observation -- held-out ones included -- would train. "
                f"Declare `split_by={_DEFAULT_SPLIT_KEY!r}` to use it, or drop the column to train on all."
            )
        return adatas, None

    def get_dataloaders(
        self,
        adata: AnnDataLike,
        **loader_kwargs: Unpack[LoaderKwargs],
    ) -> dict[str, Loader]:
        """Build one streaming data loader per split value, as declared by the schema.

        Which observations are held out is the schema's business, not this call's: the declared ``split_by``
        column is read (and required). Without one, everything trains under a single ``"train"`` loader.

        Selection is by annbatch weights over annbatch's own leaf factorization -- no subset copying. The whole
        ``adata`` is streamed; each split's primary weights pick out that split's perturbed groups
        (controls get weight 0). Controls are shared across splits and drawn from ``adata`` itself by weight;
        the loader holds just them in memory.

        The split column is part of the primary's ``group_by``, so a leaf is ``(split, *group_cols)`` and a
        split's weights exclude observations rather than whole groups. That matters when a group spans splits (a
        per-obs split rather than a per-combination one): weighting on the group columns alone would let
        the held-out loader stream training observations.

        Which group is a target and which its source comes from the schema's ``control``, or from
        its ``pairs`` for fixed pairs (see :meth:`_selection`).

        :param adata: The annotated data object to stream, or several read as one dataset.
        :type adata: class: `AnnData | Sequence[AnnData]`

        :param loader_kwargs: Forwarded to each :class:`Loader`. See :class:`LoaderKwargs` for the
            accepted options.

        :returns: Mapping from each split value (that has perturbed groups) to its loader.
        :rtype: class: `dict[str, Loader]`
        """
        for key in self._training_loader_schema:
            if key in loader_kwargs:
                raise TypeError(
                    f"{key} is owned by the schema, not per call: it is built from "
                    "`DataManagerConfig.rep_lin` / `source_rep_quad` / `target_rep_quad`. "
                    "Pass it there, not to `get_dataloaders`."
                )
        from sckitflow.data._loader import Loader

        adatas, split_by = self._resolve_split(self._parts(adata))

        if split_by is None:
            # No split at all: one loader over every perturbed group, keyed "train". With no schema to
            # group on there is nothing to weight either -- `None` streams the whole adata uniformly.
            sel = self._selection(adatas)
            if self.group_cols:
                weights = {key: 1.0 for key, tgt in zip(sel.keys, sel.is_target, strict=True) if tgt}
                controls = {key: 1.0 for key, src in zip(sel.keys, sel.is_source, strict=True) if src}
            else:
                weights, controls = None, None
            return {
                "train": Loader(
                    sel.adatas,
                    **self._training_loader_schema,
                    primary_weights=weights,
                    control_weights=controls,
                    pair_key=sel.pair_key,
                    **loader_kwargs,
                )
            }

        sel = self._selection(adatas, extra_cols=(split_by,))

        # Controls are shared across splits, so their weights carry no split (the control link does not group
        # on it). The primary's do, one leaf per (split, group).
        control_weights = {key for key, src in zip(sel.keys, sel.is_source, strict=True) if src}
        primary_weights: dict[str, dict[tuple, float]] = {}
        for extra, key, tgt in zip(sel.extras, sel.keys, sel.is_target, strict=True):
            if tgt:
                primary_weights.setdefault(str(extra[0]), {})[(*extra, *key)] = 1.0

        return {
            split_value: Loader(
                sel.adatas,
                **self._training_loader_schema,
                split_by=split_by,
                primary_weights=weights,
                control_weights=dict.fromkeys(control_weights, 1.0) or None,
                pair_key=sel.pair_key,
                **loader_kwargs,
            )
            for split_value, weights in primary_weights.items()
        }

    def get_eval_loader(
        self,
        adata: AnnDataLike,
        *,
        max_per_group: int | None = None,
        require_target_state: bool = True,
        control: dict[str, str] | None = None,
        pairs: Mapping[tuple, tuple] | None = None,
        subsample: str = "head",
        to: str | None = None,
        dtype: torch.dtype | None = None,
        device: str | None = None,
        seed: int = 0,
    ) -> EvalLoader:
        """Build a deterministic, per-group :class:`~sckitflow.data._loader.EvalLoader` for prediction.

        Walks every perturbed group once (or a ``max_per_group`` cap), each matched to its control leaf,
        yielding ``(StepData, leaf)``. Controls are identified from ``control``, or the pairs are
        named outright by ``pairs``; both arguments override the instance's, so inference is not bound
        to the controls or the pairs registered for training. With neither (``control={}``) every
        group is predicted unpaired, with no source. Selection is by annbatch weights over the whole ``adata``
        -- no subset copying.

        :param adata: The annotated data object to predict over, or several read as one dataset.
        :type adata: class: `AnnData | Sequence[AnnData]`

        :param max_per_group: Per-group cap on observations: ``None`` = all, ``N`` = at most N, ``1`` =
            predict-once-per-condition (dedup). Defaults to ``None``.
        :type max_per_group: class: `int | None`

        :param require_target_state: Whether a target state representation is read from ``adata``. Set to
            ``False`` for metadata-only prediction (``StepData["target_state"]`` is ``None``). Defaults to ``True``.
        :type require_target_state: class: `bool`

        :param control: Overrides the instance's control values for this call. Defaults to
            ``None`` (use the instance's); ``{}`` predicts unpaired.
        :type control: class: `dict[str, str] | None`

        :param pairs: Overrides the instance's fixed ``{source key: target key}`` pairs for this call.
            Defaults to ``None`` (use the instance's).
        :type pairs: class: `Mapping[tuple, tuple] | None`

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

        unpaired = control == {} and not (self._pairs if pairs is None else pairs)
        if unpaired and self.config.source_obs_conditions:
            raise ValueError("Unpaired prediction has no source cells to read `source_obs_conditions` from.")
        sel = self._selection(
            self._parts(adata, control, pairs),
            control=control,
            pairs=pairs,
        )
        if self.group_cols:
            # Primary = target groups (every non-control group when unpaired); control link = the sources.
            primary_weights = {key: 1.0 for key, tgt in zip(sel.keys, sel.is_target, strict=True) if tgt}
            control_weights = {key: 1.0 for key, src in zip(sel.keys, sel.is_source, strict=True) if src}
        else:
            # Unconditional schema: one implicit group, nothing to select or pair against.
            primary_weights, control_weights = None, None
        return EvalLoader(
            sel.adatas,
            **self._loader_schema,
            primary_weights=primary_weights,
            control_weights=control_weights,
            pair_key=sel.pair_key,
            control=control if control is not None else self._control,
            require_target_state=require_target_state,
            max_per_group=max_per_group,
            subsample=subsample,
            to=to,
            dtype=dtype,
            device=device,
            seed=seed,
        )

    @property
    def group_cols(self) -> tuple[str, ...]:
        """The columns a batch groups on: ``group_by``."""
        return tuple(self.config.group_by)

    @property
    def control(self) -> dict[str, str] | None:
        """The control values set at initialization."""
        return self._control

    @property
    def pairs(self) -> dict[tuple, tuple] | None:
        """The fixed ``{source group: target group}`` pairs set at initialization."""
        return self._pairs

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

    Sampling (``group_by``, ``control``, ``match_on``, ``pairs``) decides which cells form a batch and which sources a
    target draws; nothing of it reaches the model. Conditioning (``group_conditions``, ``target_obs_conditions``,
    ``source_obs_conditions``) is what the model sees, each condition by its name, the key of the condition encoder's
    input layer. What it expects of the ``AnnData`` is described in ``docs/data_format.md``.
    """

    target_sample_rep: RepField
    """Required. The targets' state rep, the space the flow lives in. One of ``A.X``, ``A.layers[k]`` or ``A.obsm[k]``; in a
    spec its JSON list, e.g. ``["obsm", "pca"]`` (``["layers", null]`` for ``A.X``). The sources read it too unless ``source_sample_rep`` is set."""

    source_sample_rep: RepField | None = None
    """The sources' own state rep (a reference, as ``target_sample_rep``), e.g. ATAC controls
    flowing into RNA targets. The files holding sources need only it, the files holding targets only
    ``target_sample_rep``; any width. A flow cannot start from it, so it needs ``generate_from_noise=True`` and a
    source encoder (as GENOT). ``None``: the sources' state is ``target_sample_rep`` too."""

    group_by: tuple[str, ...] = ()
    """The ``.obs`` columns a batch is stratified by: a batch is one combination of their values. ``()``: one group of
    every cell, generated from noise."""

    control: dict[str, str] | None = None
    """``{column: value}`` over ``group_by`` columns: the groups holding these values are the sources, every other group
    a target. A group condition's slot holding its column's control value is empty and leaves the set, so a control
    encodes as the empty set. Pass ``{}`` at call time (``get_eval_loader``, ``predict_adata``) to predict unpaired."""

    match_on: tuple[str, ...] = ()
    """The ``group_by`` columns a target shares with the sources it draws, e.g. ``cell_line``. ``()``: every target
    draws from every control group."""

    pairs: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] | None = None
    """``[(source group, target group), ...]``, each a tuple of ``group_by`` values: the pairs named outright instead of
    ``control`` and ``match_on``, which then only empty the control slots. A group is in at most one pair, so chains
    and two sources for one target are refused. Pairs rather than a mapping, as JSON cannot key on tuples."""

    group_conditions: dict[str, tuple[str, ...]] | None = None
    """``{name: columns}``: conditions constant per batch, read from ``group_by`` columns and encoded once per batch;
    several columns form a set, e.g. ``drug: (drug1, drug2)``. Each needs an ``encodings`` entry."""

    target_obs_conditions: dict[str, ObsConditionField] | None = None
    """``{name: reference}``: conditions of each target cell. An array (``A.obsm[k]``, ``A.layers[k]``) is used as it
    is; an ``.obs`` column (``A.obs[col]``), a categorical without missing values, is encoded per row by its
    ``encodings`` entry. Both reach the condition encoder's ``continuous_input_layers``."""

    source_obs_conditions: dict[str, ObsConditionField] | None = None
    """As ``target_obs_conditions``, of each source cell; only the files holding sources need them."""

    encodings: dict[str, str | GroupEncoderConfig] | None = None
    """``{name: encoding}`` for every group condition and ``.obs`` column condition: the key of an ``.uns`` table, a
    vector per value, or an encoder that lists its categories, e.g. ``OneHotEncoderConfig(categories=(...))``."""

    split_by: str | None = None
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
        group = self.group_conditions or {}
        cols = [col for cols in group.values() for col in cols]
        for field, read in (
            ("control", list(self.control or {})),
            ("match_on", list(self.match_on)),
            ("group_conditions", cols),
        ):
            if outside := sorted(set(read) - set(self.group_by)):
                raise ValueError(f"`{field}` reads {outside}, which are not in `group_by`.")
        if shared := sorted({col for col in cols if cols.count(col) > 1}):
            raise ValueError(f"{shared} are in several `group_conditions`; a column is in one.")
        sources = set()
        for source, target in self.pairs or ():
            if source in sources:
                raise ValueError(f"source group {source} appears in more than one entry of pairs.")
            sources.add(source)
            if len(source) != len(self.group_by) or len(target) != len(self.group_by):
                raise ValueError(f"a pair's groups are tuples of `group_by` values, got {(source, target)}.")
        names = [*group, *(self.target_obs_conditions or {}), *(self.source_obs_conditions or {})]
        if dups := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"{dups} name several conditions; a name is the key of one encoder input.")
        encoded = {*group, *self.obs_column_conditions("target"), *self.obs_column_conditions("source")}
        if missing := sorted(encoded - set(self.encodings or {})):
            raise ValueError(f"{missing} need an `encodings` entry: an .uns table key or an encoder.")
        if extra := sorted(set(self.encodings or {}) - encoded):
            raise ValueError(f"`encodings` {extra} encode no group condition or .obs column condition.")
        return self

    def obs_column_conditions(self, side: Literal["target", "source"]) -> dict[str, str]:
        """``{name: column}`` of a side's ``.obs`` column conditions, which are encoded per row."""
        conditions = (self.target_obs_conditions if side == "target" else self.source_obs_conditions) or {}
        return {name: ref.idx for name, ref in conditions.items() if is_obs_column(ref)}

    def build(self) -> DataManager:
        """The data manager."""
        return DataManager(self)
