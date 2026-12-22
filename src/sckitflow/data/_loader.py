r"""annbatch batch to ``StepData`` adapters: :class:`Loader` (training) and :class:`EvalLoader` (prediction).

Each side reads only the files containing its eligible cells. Partition weights select the rows within
those files. The target drives batching and the optional source is matched to it.

* **continuous** covariates ride as *aligned reps* (per-obs arrays, ``A.obsm[k]`` or ``A.layers[k]``);
* **categorical** condition/group encodings are computed per group at batch time (cached), keyed off the
  group the batch belongs to, as one row ``(1, c, d)``.

:class:`Loader` samples a stochastic per-batch schedule for training (one group per ``__next__``).
:class:`EvalLoader` walks every group once, deterministically, for prediction -- yielding ``(StepData,
target_group_key)`` where the key holds the target grouping values, enough to rebuild the output ``obs``
without any ``ann_df`` / container round-trip.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from anndata import AnnData
from boundannbatch import EvalLoader as BoundEvalLoader
from boundannbatch import Loader as BoundLoader
from boundannbatch import SamplerParams, Stream, obs_columns

from sckitflow.data._utils import AnnDataLike, Rep, as_adatas, rep_key


@runtime_checkable
class SupportsDLPack(Protocol):
    """Any array that can hand over its buffer without a copy."""

    def __dlpack__(self, *, stream: int | None = None) -> Any: ...


if TYPE_CHECKING:
    import torch

    # StepData lives in ``core`` (which imports ``data``); import it for typing only to avoid a
    # runtime import cycle. At runtime we build the plain dict directly (see ``_STEP_DATA_KEYS``).
    from sckitflow.core._types import StepData
    from sckitflow.data.conditions import GroupConditionConfig
    from sckitflow.data.schemas import CouplingDataSchema

# The kwargs contract for these loaders is :class:`~sckitflow.data._manager.LoaderKwargs` -- declared
# there, next to its only consumer (``DataManager.get_dataloaders``), so typing a call site does not
# drag in the annbatch stack this module imports.
__all__ = ["Loader", "EvalLoader"]


# Every StepData key, so the emitted dict is complete and consumers can index without guarding.
_STEP_DATA_KEYS = (
    "target_state",
    "target_coupling_lin",
    "target_coupling_quad",
    "target_condition_data",
    "target_group_data",
    "target_group_key",
    "target_response_data",
    "source_state",
    "source_coupling_lin",
    "source_coupling_quad",
    "source_condition_data",
    "source_group_data",
    "target_dataset",
    "target_row",
    "source_dataset",
    "source_row",
    "n_obs",
)

Side = Literal["source", "target"]

# boundannbatch returns target batches under its reserved primary stream key.
_TARGET_STREAM = "primary"
_SOURCE_STREAM = "source"

# Coupling terms
_TARGET_LIN_TERM = "target_coupling_lin"
_TARGET_QUAD_TERM = "target_coupling_quad"
_SOURCE_LIN_TERM = "source_coupling_lin"
_SOURCE_QUAD_TERM = "source_coupling_quad"


def _tile_index(n_source: int, batch_size: int) -> np.ndarray:
    """Row index aligning ``n_source`` source rows to ``batch_size``: sliced when longer, tiled when shorter."""
    if n_source == 0:
        raise ValueError(
            "a group was matched to zero source observations, so there is no source to flow from. Check that "
            "every group value present in the targets also has sources (matching is on the `match_on` "
            "columns), or predict unpaired by passing `source={}`."
        )
    return np.arange(batch_size) % n_source


def _as_tensor(array: SupportsDLPack) -> torch.Tensor:
    """Any streamed array -> ``torch.Tensor`` sharing its buffer, on the device it already lives."""
    import torch

    if isinstance(array, torch.Tensor):
        return array
    if isinstance(array, np.ndarray):
        return torch.as_tensor(array)
    if not isinstance(array, SupportsDLPack):
        raise TypeError(
            f"cannot convert a streamed {type(array).__name__} to a torch tensor without copying: expected "
            "a numpy/torch array, or an array exposing the DLPack protocol (`__dlpack__`, e.g. cupy on a "
            "GPU-resident read window). Check that the streamed rep holds a dense array."
        )
    return torch.from_dlpack(array)


# The schema field each coupling term is read from, for error messages.
_COUPLING_FIELD = {
    _SOURCE_LIN_TERM: "rep_lin",
    _TARGET_LIN_TERM: "rep_lin",
    _SOURCE_QUAD_TERM: "source_rep_quad",
    _TARGET_QUAD_TERM: "target_rep_quad",
}


def _merge_reps(*groups: Iterable[Rep]) -> tuple[Rep, ...]:
    seen: dict[Rep, None] = {}
    for g in groups:
        for loc in g:
            seen.setdefault(loc, None)
    return tuple(seen)


class _StepDataBridge:
    """Shared annbatch batch -> ``StepData`` machinery for :class:`Loader` and :class:`EvalLoader`.

    Owns the schema-derived rep locations, the ordered group leaves + a representative row per group, the
    per-group categorical encoding (cached), and the assembly of one annbatch batch into a ``StepData``.
    Subclasses build the concrete annbatch loader (sampling vs deterministic) and drive iteration.
    """

    def __init__(
        self,
        adata: AnnDataLike,
        *,
        group_cols: Sequence[str] = (),
        match_on: Sequence[str] = (),
        group_conditions: Mapping[str, GroupConditionConfig] | None = None,
        coupling_schema: CouplingDataSchema | None = None,
        target_sample_rep: Rep,
        source_sample_rep: Rep | None = None,
        response_covs: Collection[Rep] = (),
        target_obs_conditions: Mapping[str, Rep] | None = None,
        source_obs_conditions: Mapping[str, Rep] | None = None,
        source_partition_cols: Sequence[str] | None = None,
        target_partition_cols: Sequence[str] | None = None,
        dtype: torch.dtype | None = None,
        device: str | None = None,
        assert_device: bool = True,
    ) -> None:
        # What answers the *per-group* question at batch time; everything else
        # the schema declares is read once here, into the locs and columns below.
        self._target_group_conditions = dict(group_conditions or {})
        self._match_on = tuple(match_on)
        self._dtype = dtype
        # Compared by device *type* ("cuda" vs "cuda:0"), matching the module's own device.
        self._device = device
        self._device_type = device.split(":")[0] if device is not None else None
        self._assert_device = assert_device
        self._target_state_loc = target_sample_rep
        # The sources' state: their own rep when the schema gives them one, else the targets'.
        self._source_state_loc = source_sample_rep if source_sample_rep is not None else target_sample_rep
        self._target_group_cols: tuple[str, ...] = tuple(group_cols)
        self._source_partition_cols = tuple(source_partition_cols if source_partition_cols is not None else group_cols)
        self._target_partition_cols = tuple(target_partition_cols if target_partition_cols is not None else group_cols)
        self._target_group_positions = tuple(self._target_partition_cols.index(c) for c in group_cols)
        adatas = as_adatas(adata)
        # Per-obs covariates ride as aligned reps, {StepData dict key: reference}: a condition by its name (two may
        # share an array), a response covariate by its array key.
        self._target_obs_locs: dict[str, Rep] = dict(target_obs_conditions or {})
        self._target_response_locs: dict[str, Rep] = {rep_key(r): r for r in response_covs}
        self._source_obs_locs: dict[str, Rep] = dict(source_obs_conditions or {})

        # Handle coupling terms and construct coupling locs dictionary
        # {StepData key: reference}; one reference may serve several terms
        self._source_terms = coupling_schema.source_terms if coupling_schema is not None else {}
        self._target_terms = coupling_schema.target_terms if coupling_schema is not None else {}
        # Which schema field asks for each rep, so a missing one is reported by the name the user set.
        self._rep_fields: dict[Rep, list[str]] = {}
        for loc, field in [
            (self._target_state_loc, "target_sample_rep"),
            (self._source_state_loc, "source_sample_rep" if source_sample_rep is not None else "target_sample_rep"),
            *((loc, f"conditions[{key!r}]") for key, loc in self._target_obs_locs.items()),
            *((loc, "response covariates") for loc in self._target_response_locs.values()),
            *((loc, f"conditions[{key!r}]") for key, loc in self._source_obs_locs.items()),
            *((loc, _COUPLING_FIELD[t]) for t, loc in self._source_terms.items()),
            *((loc, _COUPLING_FIELD[t]) for t, loc in self._target_terms.items()),
        ]:
            if field not in self._rep_fields.setdefault(loc, []):
                self._rep_fields[loc].append(field)

        self._adatas = adatas
        self._uns = adatas[0].uns  # the tables groups are encoded from; the same in every AnnData
        self._target_group_cache: dict[tuple, dict[str, Any]] = {}

    def _conform(self, tensor: Any, *, streamed: bool = True) -> Any:
        """Cast one tensor to the configured ``dtype`` and assert its ``device`` -- the single place both apply.

        ``device`` is checked, never fixed, for a ``streamed`` tensor *when the loader asserts it*: those come
        straight off annbatch, which already reads on the streaming device, so a mismatch means the read window is
        on the wrong device and *every* training batch would be copied. That is a real problem and it fails
        here rather than being silently paid for -- the fix is ``preload_to_gpu=True``, annbatch's GPU-resident
        read window. :class:`EvalLoader` passes ``assert_device=False``: annbatch's eval path reads rows directly,
        so there is no read window to place on the device, its one copy per group is the only option, and
        raising would just make GPU prediction impossible. The per-group ``uns`` encodings are not streamed --
        they are host arrays by construction, so they are moved once, when their cache entry is first filled.
        """
        if self._dtype is not None and tensor.dtype is not self._dtype:
            tensor = tensor.to(self._dtype)
        if self._device_type is not None and tensor.device.type != self._device_type:
            if streamed and self._assert_device:
                raise RuntimeError(
                    f"batches stream on {tensor.device.type!r} but the method runs on {self._device!r}; "
                    "every batch would be copied across devices. Stream on the compute device instead "
                    "(`preload_to_gpu=True`, annbatch's GPU-resident read window), or run the method where the "
                    "data is."
                )
            tensor = tensor.to(self._device)
        return tensor

    def _target_group_key(self, partition: tuple) -> tuple:
        """Return the public target key, dropping selection-only columns."""
        return tuple(partition[i] for i in self._target_group_positions)

    def _align_source(self, source_state: Any, batch_size: int) -> Any:
        """Row-align the source to ``batch_size``, slicing it when longer and tiling it when shorter."""
        if source_state is None or int(source_state.shape[0]) == batch_size:
            return source_state
        import torch

        idx = _tile_index(int(source_state.shape[0]), batch_size)
        return source_state[torch.as_tensor(idx, device=source_state.device)]

    def _step_data_from_batch(self, batch: dict, target_group_key: tuple, *, has_state: bool, n_rows: int) -> StepData:
        """Convert an annbatch batch and its target group key into a ``StepData``.

        The categorical encodings (groups and categorical conditions) are cached per group, one row
        ``(1, c, d)``, in ``target_group_data``; continuous covariates are the per-obs aligned reps already in the
        batch, in ``target_condition_data`` (the sources' in ``source_condition_data``), and the source is row-aligned
        to the same count, ``n_obs``. ``has_state=False`` omits the target state (metadata-only prediction), and
        ``n_rows`` is the caller's row count for that case.
        """
        target_batch = batch[_TARGET_STREAM]
        source_batch = batch.get(_SOURCE_STREAM)
        target_state = _as_tensor(target_batch[self._target_state_loc]) if has_state else None
        source_state = _as_tensor(source_batch[self._source_state_loc]) if source_batch is not None else None
        if target_group_key not in self._target_group_cache:
            target_group = pd.DataFrame([target_group_key], columns=list(self._target_group_cols))
            self._target_group_cache[target_group_key] = {
                name: self._conform(_as_tensor(c.encode(name, target_group, self._uns)), streamed=False)
                for name, c in self._target_group_conditions.items()
            }
        target_group_data = self._target_group_cache[target_group_key]
        # continuous covariates: per-obs aligned reps (present only when the stream carries them)
        target_condition = {
            key: _as_tensor(target_batch[loc]) for key, loc in self._target_obs_locs.items() if loc in target_batch
        }
        target_response = {
            key: _as_tensor(target_batch[loc]) for key, loc in self._target_response_locs.items() if loc in target_batch
        }
        # Prefer the number of delivered rows, falling back to the metadata-only count.
        first = next(
            (v for v in (target_state, *target_condition.values(), *target_response.values()) if v is not None), None
        )
        batch_size = n_rows if first is None else int(first.shape[0])
        source_state = self._align_source(source_state, batch_size)
        source_condition = {  # aligned as source_state is
            key: self._align_source(_as_tensor(source_batch[loc]), batch_size)
            for key, loc in self._source_obs_locs.items()
            if source_batch is not None and loc in source_batch
        }

        step_data: dict[str, Any] = dict.fromkeys(_STEP_DATA_KEYS)
        step_data["target_state"] = target_state
        step_data["source_state"] = source_state
        step_data["target_condition_data"] = target_condition or None
        step_data["source_condition_data"] = source_condition or None
        step_data["target_group_data"] = target_group_data or None
        step_data["target_response_data"] = target_response or None
        step_data["n_obs"] = batch_size
        if source_batch is not None:
            step_data.update({k: _as_tensor(source_batch[loc]) for k, loc in self._source_terms.items()})
        if has_state:
            step_data.update({k: _as_tensor(target_batch[loc]) for k, loc in self._target_terms.items()})
        if self._dtype is not None or self._device is not None:
            for key, value in step_data.items():
                if value is not None and key != "n_obs":
                    step_data[key] = (
                        {k: self._conform(v) for k, v in value.items()}
                        if isinstance(value, dict)
                        else self._conform(value)
                    )
        step_data["target_group_key"] = target_group_key
        return step_data  # type: ignore[return-value]

    def _build_source_stream(
        self,
        source_weights: dict[tuple, float] | None,
        *,
        in_memory: bool = False,
    ) -> Stream | None:
        if source_weights is not None and len(source_weights) > 0:
            return Stream(
                "source",
                group_by=self._source_partition_cols,
                reps=_merge_reps(
                    (self._source_state_loc,), self._source_obs_locs.values(), self._source_terms.values()
                ),
                weights=source_weights,
                match_on=self._match_on,
                in_memory=in_memory,
            )
        return None

    def _file_indices_by_stream(
        self,
        target_stream: Stream,
        source_stream: Stream | None,
        role_files: Mapping[Side, Sequence[int]] | None,
    ) -> dict[Side, tuple[int, ...]]:
        """The files each stream reads, checked to agree on the linear coupling width."""
        streams: dict[Side, Stream] = {"target": target_stream}
        if source_stream is not None:
            streams["source"] = source_stream
        indices = {side: self._file_indices(stream, side, role_files) for side, stream in streams.items()}
        # Linear coupling compares both sides in a shared space.
        if source_stream is not None and (loc := self._source_terms.get(_SOURCE_LIN_TERM)) is not None:
            widths = {(side, i): int(self._adatas[i][loc].shape[1]) for side, files in indices.items() for i in files}
            if len(set(widths.values())) > 1:
                where = ", ".join(f"{w} wide in AnnData {i} ({side}s)" for (side, i), w in sorted(widths.items()))
                raise ValueError(
                    f"{loc} ({' / '.join(self._rep_fields.get(loc, ['rep']))}) is {where}. The linear coupling "
                    "term compares sources with targets directly, so it needs one width in every file; align the "
                    "files to it (one PCA fitted over all of them, or an embedding both sides share when their states "
                    "live in different spaces), or match across spaces with the quadratic terms alone."
                )

        return indices

    def _files_by_stream(self) -> dict[str, list[AnnData]]:
        return {side: [self._adatas[i] for i in files] for side, files in self._file_indices_by_side.items()}

    def _file_indices(
        self, stream: Stream, side: Side, role_files: Mapping[Side, Sequence[int]] | None
    ) -> tuple[int, ...]:
        # Direct loader calls may omit the file selection already computed by DataManager.
        if role_files is not None:
            held = role_files[side]
        elif stream.weights is None:
            held = range(len(self._adatas))
        else:
            selected = {key for key, weight in stream.weights.items() if weight > 0}
            held = [
                i
                for i, a in enumerate(self._adatas)
                if not selected.isdisjoint(
                    map(tuple, obs_columns(a, list(stream.group_by)).drop_duplicates().to_numpy())
                )
            ]
        if not held:
            raise ValueError(
                f"None of the {len(self._adatas)} AnnData holds a {side} cell the schema selects, so there is "
                f"nothing to stream for the {side} side. Check that the group and condition values in the "
                f"schema (e.g. `source`) match the data's obs."
            )
        for i in held:
            missing = [loc for loc in stream.reps if not loc.isin(self._adatas[i])]
            if missing:
                described = ", ".join(f"{loc} ({' / '.join(self._rep_fields.get(loc, ['rep']))})" for loc in missing)
                raise ValueError(
                    f"AnnData {i} of {len(self._adatas)} holds {side} cells but lacks {described}, which the "
                    f"{side} side reads. Add it to that AnnData; each file only needs the reps of the cells it holds "
                    f"(e.g. `source_rep_quad` only where the sources are)."
                )
        return tuple(held)

    @property
    def group_cols(self) -> tuple[str, ...]:
        """Target columns in the order of the returned group key."""
        return self._target_group_cols

    @property
    def target_obs_keys(self) -> tuple[str, ...]:
        """The targets' per-obs condition names, the keys of ``target_condition_data``."""
        return tuple(self._target_obs_locs)

    @property
    def source_obs_keys(self) -> tuple[str, ...]:
        """The sources' per-obs condition names, the keys of ``source_condition_data``."""
        return tuple(self._source_obs_locs)

    @property
    def resp_keys(self) -> tuple[str, ...]:
        """Continuous response covariate keys carried per-obs in ``target_response_data``."""
        return tuple(self._target_response_locs)


class Loader(_StepDataBridge):
    """Yields ``StepData`` batches for one population, backed by :class:`boundannbatch.Loader`.

    :param adata: The annotated data object to stream (the whole thing -- selection is by weights).
    :type adata: class: `AnnData | Sequence[AnnData]`

    :param group_cols: The target grouping columns: a batch is one combination of their values.
    :type group_cols: class: `Sequence[str]`

    :param match_on: The group columns a source shares with the targets it is drawn for.
    :type match_on: class: `Sequence[str]`

    :param group_conditions: ``{name: GroupConditionConfig}`` encoded once per group into ``target_group_data``.
    :type group_conditions: class: `Mapping[str, GroupConditionConfig] | None`


    :param coupling_schema: The optional coupling schema. When provided, its linear
        (``rep_lin``) and per-side quadratic (``source_rep_quad`` / ``target_rep_quad``)
        reps are streamed alongside the state and surfaced as the
        ``source_coupling_*`` / ``target_coupling_*`` keys of each emitted ``StepData``.
        Defaults to `None`, in which case no coupling data is streamed.
    :type coupling_schema: class: `CouplingDataSchema | None`

    :param target_sample_rep: The reference (``A.X``, ``A.layers[k]`` or ``A.obsm[k]``) to the targets' state
        representation.
    :type target_sample_rep: class: `Rep`

    :param source_sample_rep: The reference to the sources' own state rep; ``None`` reads them from
        ``target_sample_rep`` too.
    :type source_sample_rep: class: `Rep | None`

    :param response_covs: Continuous response covariate references, streamed per-obs into
        ``target_response_data`` under their array key.
    :type response_covs: class: `Collection[Rep]`

    :param target_obs_conditions: ``{name: array}`` streamed per-obs with the targets into ``target_condition_data``.
    :type target_obs_conditions: class: `Mapping[str, Rep] | None`

    :param source_obs_conditions: ``{name: array}`` streamed per-obs with the sources into ``source_condition_data``,
        row-aligned with ``source_state``.
    :type source_obs_conditions: class: `Mapping[str, Rep] | None`

    :param target_weights: Weights keyed by target partition.
    :param source_in_memory: Materialize eligible sources once instead of streaming.
    :param source_chunk_size: Source rows per read, one for in-memory sources.
    :param source_preload_nchunks: Source chunks per read window.

    :param source_weights: annbatch ``{group tuple: weight}`` selecting sources out of ``adata`` itself.
        ``None`` => unpaired.
    :type source_weights: class: `dict | None`

    :param source_partition_cols: Source weight columns, including selectors.
    :param target_partition_cols: Target weight columns, including selectors.
    :param role_files: Input file indices selected by side for this loader.

    :param dtype: Torch dtype every emitted tensor is cast to (``None`` = leave as streamed). Set from the
        method's ``dtype`` so a ``float64`` source does not reach ``float32`` modules.
    :type dtype: class: `torch.dtype | None`

    :param device: Device the streamed batches must *already* be on (``None`` = no check). This is an
        assertion, not a move: a mismatch means every batch would be copied, so it raises instead. Pass
        ``preload_to_gpu=True`` to actually stream on a GPU.
    :type device: class: `str | None`

    :param preload_to_gpu: Hand annbatch a GPU-resident read window, so batches arrive on the device
        instead of being copied there (requires ``sckitflow[cupy-cuda12]`` or ``[cupy-cuda13]``). Defaults to ``False``.
    :type preload_to_gpu: class: `bool`

    :param n_iters: Number of batches one pass yields. ``None`` = one epoch over the targets. The trainer
        sets this to the training-step count (via :meth:`set_n_iters`) and iterates the loader.
    :type n_iters: class: `int | None`

    :param return_index: Add ``{target,source}_row`` to each batch: int64 tensors giving where each
        ``target_state`` / ``source_state`` row sits in its AnnData. With several AnnData,
        ``{target,source}_dataset`` also give that AnnData's position in ``adata``; with one they stay ``None``.
        A row is ``adata[dataset][row]``, ``adata[row]`` for a single AnnData. Defaults to ``False``.
    :type return_index: class: `bool`
    """

    def __init__(
        self,
        adata: AnnDataLike,
        *,
        group_cols: Sequence[str] = (),
        match_on: Sequence[str] = (),
        group_conditions: Mapping[str, GroupConditionConfig] | None = None,
        coupling_schema: CouplingDataSchema | None = None,
        target_sample_rep: Rep,
        source_sample_rep: Rep | None = None,
        response_covs: Collection[Rep] = (),
        target_obs_conditions: Mapping[str, Rep] | None = None,
        source_obs_conditions: Mapping[str, Rep] | None = None,
        source_in_memory: bool = True,
        source_chunk_size: int = 1,
        source_preload_nchunks: int | None = None,
        target_weights: dict[tuple, float] | None = None,
        source_weights: dict[tuple, float] | None = None,
        source_partition_cols: Sequence[str] | None = None,
        target_partition_cols: Sequence[str] | None = None,
        role_files: Mapping[Side, Sequence[int]] | None = None,
        to: str | None = None,
        dtype: torch.dtype | None = None,
        device: str | None = None,
        seed: int = 0,
        n_iters: int | None = None,
        batch_size: int = 128,
        chunk_size: int = 1,
        preload_nchunks: int | None = None,
        preload_to_gpu: bool = False,
        return_index: bool = False,
    ) -> None:
        super().__init__(
            adata,
            group_cols=group_cols,
            match_on=match_on,
            group_conditions=group_conditions,
            coupling_schema=coupling_schema,
            target_sample_rep=target_sample_rep,
            source_sample_rep=source_sample_rep,
            response_covs=response_covs,
            target_obs_conditions=target_obs_conditions,
            source_obs_conditions=source_obs_conditions,
            source_partition_cols=source_partition_cols,
            target_partition_cols=target_partition_cols,
            dtype=dtype,
            device=device,
        )
        if chunk_size < 1 or source_chunk_size < 1:
            raise ValueError("Both chunk sizes must be positive.")
        self._rows_per_batch = batch_size
        self._return_index = return_index
        sampler = SamplerParams(
            batch_size=batch_size,
            chunk_size=chunk_size,
            preload_nchunks=preload_nchunks if preload_nchunks is not None else batch_size // chunk_size,
        )

        # Merge representations to avoid duplicates.
        target_reps = _merge_reps(
            (self._target_state_loc,),
            self._target_obs_locs.values(),
            self._target_response_locs.values(),
            self._target_terms.values(),
        )

        target_stream = Stream(
            "target",
            group_by=self._target_partition_cols,
            reps=target_reps,
            weights=target_weights,
        )
        source_stream = self._build_source_stream(source_weights, in_memory=source_in_memory)
        stream_samplers = {}
        if source_stream is not None:
            if source_preload_nchunks is None and source_chunk_size > batch_size:
                raise ValueError(
                    f"source_chunk_size={source_chunk_size} exceeds batch_size={batch_size}; lower it or set "
                    "source_preload_nchunks."
                )
            stream_samplers[_SOURCE_STREAM] = SamplerParams(
                batch_size=batch_size,
                chunk_size=source_chunk_size,
                preload_nchunks=source_preload_nchunks
                if source_preload_nchunks is not None
                else batch_size // source_chunk_size,
            )
        links = {_SOURCE_STREAM: source_stream} if source_stream is not None else {}
        self._file_indices_by_side = self._file_indices_by_stream(target_stream, source_stream, role_files)

        # Make the annbatch loader finite (one epoch by default) so a plain pass terminates and is
        # re-iterable; the caller (e.g. the trainer) sets the training length via `set_n_iters`.
        self._loader = BoundLoader(
            self._files_by_stream(),
            primary=target_stream,
            links=links,
            seed=seed,
            to=to,
            preload_to_gpu=preload_to_gpu,
            sampler=sampler,
            stream_samplers=stream_samplers,
        )
        self._loader.set_n_iters(n_iters if n_iters is not None else self._loader.n_batches)

    def set_n_iters(self, n_iters: int) -> Loader:
        """Set how many batches one pass yields (delegates to annbatch ``set_n_iters``); returns ``self``."""
        if n_iters is None:
            raise ValueError("n_iters must be a positive integer; this loader is always a finite pass.")
        self._loader.set_n_iters(n_iters)
        return self

    def __iter__(self) -> Iterator[StepData]:
        """One finite pass of training batches."""
        for batch in self._loader:
            target_group_key = self._target_group_key(batch["leaves"][_TARGET_STREAM])
            # every training batch is exactly `batch_size` rows (the sampler drops the short tail)
            step_data = self._step_data_from_batch(batch, target_group_key, has_state=True, n_rows=self._rows_per_batch)
            if self._return_index:
                import torch

                # set after dtype conversion so they stay int64; the source aligned as `_align_source` aligns its state
                rows = batch["rows"]
                rows_by_side: dict[Side, np.ndarray] = {"target": rows[_TARGET_STREAM]}
                if _SOURCE_STREAM in batch:
                    source_rows = rows[_SOURCE_STREAM]
                    rows_by_side["source"] = source_rows[_tile_index(len(source_rows), step_data["n_obs"])]
                for side, side_rows in rows_by_side.items():
                    file_indices = np.asarray(self._file_indices_by_side[side])
                    stops = np.cumsum([self._adatas[k].n_obs for k in file_indices])
                    which = np.searchsorted(stops, side_rows, side="right")
                    dataset = file_indices[which]
                    row = side_rows - np.r_[0, stops[:-1]][which]
                    step_data[f"{side}_row"] = torch.as_tensor(row)
                    if len(self._adatas) > 1:
                        step_data[f"{side}_dataset"] = torch.as_tensor(dataset)
            yield step_data

    def __len__(self) -> int:
        """Number of batches one pass yields (annbatch's ``n_iters``, set finite in ``__init__``)."""
        return int(self._loader.n_iters)


class EvalLoader(_StepDataBridge):
    """Deterministic, per-group ``(StepData, target_group_key)`` for prediction, backed by :class:`boundannbatch.EvalLoader`.

    .. note::
        Unlike :class:`Loader`, this loader does **not** stream coupling terms.
        Coupling is a training-time alignment between source and target populations;
        at prediction and validation time there is nothing to align against, and the
        emitted ``StepData`` carries ``None`` for every ``*_coupling_*`` key.

        If you later need coupling at eval -- e.g. for a GW alignment diagnostic --
        add an explicit opt-in here (``stream_coupling: bool = False``) rather than
        accepting a bare ``coupling_schema``: the schema-only form invites the caller
        to pass one and silently get coupling behaviour they did not ask for.

    Walks every selected target group once (full coverage, or a ``max_per_group`` cap that at ``1`` becomes
    predict-once-per-condition). The target group key lists values in ``group_cols`` order so the caller
    can rebuild the output ``obs``. With a source, ``source_obs_names`` maps each key to the names of the source rows
    behind its ``source_state``, one per row.

    :param group_cols: The target grouping columns; see :class:`Loader`.
    :param match_on: The columns sources are matched on; see :class:`Loader`.
    :param group_conditions: The group conditions; see :class:`Loader`.

    :param target_sample_rep: The reference to the targets' state representation.
    :type target_sample_rep: class: `Rep`

    :param source_sample_rep: The reference to the sources' own state rep; ``None`` reads them from
        ``target_sample_rep`` too.
    :type source_sample_rep: class: `Rep | None`

    :param response_covs: Continuous response covariate references; see :class:`Loader`.
    :type response_covs: class: `Collection[Rep]`

    :param target_obs_conditions: The targets' per-obs conditions; see :class:`Loader`.
    :param source_obs_conditions: The sources' per-obs conditions; see :class:`Loader`.

    :param require_target_state: When ``False``, the target state is not read (metadata-only prediction);
        ``StepData["target_state"]`` is ``None`` and batches carry only conditioning.
    :type require_target_state: class: `bool`

    :param max_per_group: Per-group cap (``None`` = all observations, ``N`` = at most N, ``1`` = one representative
        per group / dedup). See :class:`boundannbatch.EvalLoader`.
    :type max_per_group: class: `int | None`

    :param source_partition_cols: Source weight columns, including selectors.
    :param target_partition_cols: Target weight columns, including selectors.
    :param role_files: Input file indices selected by side for this loader.

    :param dtype: Torch dtype every emitted tensor is cast to (``None`` = leave as streamed).
    :type dtype: class: `torch.dtype | None`

    :param device: Device every emitted tensor is moved to (``None`` = leave as streamed). Unlike
        :class:`Loader` this *moves* rather than asserts: annbatch's eval path reads rows directly, so there is no
        read window to place on the device and the one copy per group is unavoidable.
    :type device: class: `str | None`
    """

    def __init__(
        self,
        adata: AnnDataLike,
        *,
        group_cols: Sequence[str] = (),
        match_on: Sequence[str] = (),
        group_conditions: Mapping[str, GroupConditionConfig] | None = None,
        target_sample_rep: Rep,
        source_sample_rep: Rep | None = None,
        response_covs: Collection[Rep] = (),
        target_obs_conditions: Mapping[str, Rep] | None = None,
        source_obs_conditions: Mapping[str, Rep] | None = None,
        target_weights: dict[tuple, float] | None = None,
        source_weights: dict[tuple, float] | None = None,
        source_partition_cols: Sequence[str] | None = None,
        target_partition_cols: Sequence[str] | None = None,
        role_files: Mapping[Side, Sequence[int]] | None = None,
        require_target_state: bool = True,
        max_per_group: int | None = None,
        subsample: str = "head",
        to: str | None = None,
        dtype: torch.dtype | None = None,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(
            adata,
            group_cols=group_cols,
            match_on=match_on,
            group_conditions=group_conditions,
            target_sample_rep=target_sample_rep,
            source_sample_rep=source_sample_rep,
            response_covs=response_covs,
            target_obs_conditions=target_obs_conditions,
            source_obs_conditions=source_obs_conditions,
            source_partition_cols=source_partition_cols,
            target_partition_cols=target_partition_cols,
            dtype=dtype,
            device=device,
            assert_device=False,
        )
        self._has_state = require_target_state
        state_reps = (self._target_state_loc,) if require_target_state else ()
        # No coupling reps: this loader never streams coupling (see class docstring).
        target_reps = _merge_reps(
            state_reps,
            self._target_obs_locs.values(),
            self._target_response_locs.values(),
        )

        target_stream = Stream(
            "target",
            group_by=self._target_partition_cols,
            reps=target_reps,
            weights=target_weights,
        )
        # Source link, matched on `match_on`: sources always carry a state to flow from.
        source_stream = self._build_source_stream(source_weights)
        links = {_SOURCE_STREAM: source_stream} if source_stream is not None else {}
        self._file_indices_by_side = self._file_indices_by_stream(target_stream, source_stream, role_files)
        self.source_obs_names: dict[tuple, np.ndarray] = {}

        self._loader = BoundEvalLoader(
            self._files_by_stream(),
            primary=target_stream,
            links=links,
            to=to,
            max_per_group=max_per_group,
            subsample=subsample,
            seed=seed,
        )

    def __iter__(self) -> Iterator[tuple[StepData, tuple]]:
        """Yield ``(StepData, target_group_key)`` per selected group, deterministically."""
        self.source_obs_names = {}
        for batch in self._loader:
            target_group_key = self._target_group_key(batch["leaf"])
            n_rows = len(batch["rows"][_TARGET_STREAM])
            step_data = self._step_data_from_batch(batch, target_group_key, has_state=self._has_state, n_rows=n_rows)
            if _SOURCE_STREAM in batch:
                # aligned as `_align_source` aligns the source state; kept by target group, as Lightning fetches ahead
                rows = batch["rows"][_SOURCE_STREAM]
                self.source_obs_names[target_group_key] = self._source_names[
                    rows[_tile_index(len(rows), step_data["n_obs"])]
                ]
            yield step_data, target_group_key

    @cached_property
    def _source_names(self) -> np.ndarray:
        """The obs names of the sources, indexed by annbatch's global rows (its files in list order)."""
        files = self._file_indices_by_side.get("source", ())
        return np.concatenate([self._adatas[i].obs_names.to_numpy(dtype=str) for i in files])

    def __len__(self) -> int:
        """Number of groups (== number of batches) this pass yields."""
        return len(self._loader)
