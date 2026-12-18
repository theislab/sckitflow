"""Resolve sampling populations and eligible physical partitions without slicing AnnData."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import pandas as pd
from anndata.acc import AdRef

from sckitflow.data._utils import obs_name

if TYPE_CHECKING:
    from anndata import AnnData

type SourceValue = str | bool | int | float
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

    def keys(self, part: AnnData) -> list[tuple]:
        """Only files containing this role need its grouping columns."""
        cols = self.columns
        if len(cols) == 0:
            return [()] if part.n_obs > 0 else []
        rows = part.obs.loc[:, list(cols)].drop_duplicates()
        keys = []
        for key in map(tuple, rows.to_numpy()):
            selected = bool(self.selector) and key[: len(self.selector)] == tuple(self.selector.values())
            if selected == self.is_source:
                if any(pd.isna(v) for v in key):
                    raise ValueError(f"Missing observation value in partition {cols}: {key}")
                keys.append(key)
        return keys

    def matched(self, keys: Iterable[tuple], match_on: Sequence[str]) -> set[tuple]:
        """The ``match_on`` values the keys cover."""
        positions = [self.columns.index(c) for c in match_on]
        return {tuple(key[i] for i in positions) for key in keys}

    def labels(self, keys: list[tuple]) -> list[str]:
        if self.split_by is None:
            return []
        pos = self.columns.index(self.split_by)
        return [str(k[pos]) for k in keys if k[pos] != "all"]

    def weights(self, keys: list[tuple], split: str | None) -> dict[tuple, float]:
        """One eligible physical key per population. Repeated runs share that key."""
        pos = self.columns.index(self.split_by) if self.split_by is not None else None
        eligible = {}
        for key in keys:
            if pos is not None and str(key[pos]) not in (split, "all"):
                continue
            group = self.project(key)
            if group in eligible and eligible[group] != key:
                side = "source" if self.is_source else "target"
                raise ValueError(
                    f"Multiple eligible partitions for {side} group {group} in split {split!r}: "
                    f"{eligible[group]} and {key}. Use a boolean source column or separate groups."
                )
            eligible[group] = key
        return dict.fromkeys(eligible.values(), 1.0)


def selector_values(source: str | dict[str, SourceValue] | None) -> dict[str, SourceValue]:
    return {source: True} if isinstance(source, str) else ({} if source is None else source)
