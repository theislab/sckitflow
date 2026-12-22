"""Resolve sampling populations and eligible physical partitions without slicing AnnData."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from anndata.acc import AdRef

from sckitflow.data._utils import obs_name

if TYPE_CHECKING:
    import numpy as np
    from anndata import AnnData

type SourceValue = str | bool | int | float

SHARED_SPLIT = "all"
"""Split label for rows every split uses."""
TRAIN_SPLIT = "train"
"""The split trained on, and the name of the only loader without ``split_by``."""
SAMPLING_DOCS = "https://sckitflow.readthedocs.io/en/latest/example_experiments.html#what-sampling-can-express"
type Source = str | AdRef | Mapping[str | AdRef, SourceValue]


def normalize_source(source: Source | None) -> str | dict[str, SourceValue] | None:
    """Accept the same source forms in a schema and in a prediction override."""
    if source is None:
        return None
    if not isinstance(source, Mapping):
        return obs_name(source)
    values = {obs_name(key): value for key, value in source.items()}
    if len(values) != len(source):
        raise ValueError("A source selector cannot name the same column twice.")
    return values


@dataclass(frozen=True)
class Population:
    """One side's logical groups and the physical keys used by boundannbatch."""

    groups: tuple[str, ...]
    selector: dict[str, SourceValue]
    split_by: str | None
    is_source: bool

    @cached_property
    def columns(self) -> tuple[str, ...]:
        split = (self.split_by,) if self.split_by is not None else ()
        return tuple(dict.fromkeys((*self.selector, *split, *self.groups)))

    @cached_property
    def positions(self) -> tuple[int, ...]:
        return tuple(self.columns.index(c) for c in self.groups)

    def project(self, key: tuple) -> tuple:
        return tuple(key[i] for i in self.positions)

    def keys(self, part: AnnData, mask: np.ndarray) -> list[tuple]:
        """Only files containing this role need its grouping columns."""
        if not mask.any():
            return []
        if len(self.columns) == 0:
            return [()]
        rows = part.obs.loc[mask, list(self.columns)].drop_duplicates()
        if rows.isna().any().any():
            raise ValueError(f"Missing observation value in partition {self.columns}")
        return list(rows.itertuples(index=False, name=None))

    def matched(self, keys: Iterable[tuple], match_on: Sequence[str]) -> set[tuple]:
        """The ``match_on`` values the keys cover."""
        positions = [self.columns.index(c) for c in match_on]
        return {tuple(key[i] for i in positions) for key in keys}

    def labels(self, keys: list[tuple]) -> list[str]:
        if self.split_by is None:
            return []
        pos = self.columns.index(self.split_by)
        return [str(k[pos]) for k in keys]

    def weights(self, keys: list[tuple], split: str | None) -> dict[tuple, float]:
        """One eligible physical key per population. Repeated runs share that key."""
        pos = self.columns.index(self.split_by) if self.split_by is not None else None
        eligible = {}
        for key in keys:
            if pos is not None and str(key[pos]) not in (split, SHARED_SPLIT):
                continue
            group = self.project(key)
            if group in eligible and eligible[group] != key:
                side = "source" if self.is_source else "target"
                where = "" if self.split_by is None else f" in split {split!r}"
                differ = [c for c, a, b in zip(self.columns, eligible[group], key, strict=True) if a != b]
                fix = (
                    f"give all of the group's rows one label, {SHARED_SPLIT!r} or {split!r}"
                    if self.split_by in differ
                    else f"add {differ} to {side}_group_by or select sources with a boolean column"
                )
                raise ValueError(
                    f"Multiple eligible partitions for {side} group {group}{where}: its rows differ "
                    f"in {differ}. To fix, {fix}. See {SAMPLING_DOCS}"
                )
            eligible[group] = key
        return dict.fromkeys(eligible.values(), 1.0)


def selector_values(source: str | dict[str, SourceValue] | None) -> dict[str, SourceValue]:
    return {source: True} if isinstance(source, str) else ({} if source is None else source)
