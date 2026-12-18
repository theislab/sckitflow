"""Resolve sampling populations and eligible physical partitions without slicing AnnData."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from anndata import AnnData

type Source = str | dict[str, str | bool | int | float]


@dataclass(frozen=True)
class Population:
    """One side's logical groups and the physical keys used by boundannbatch."""

    groups: tuple[str, ...]
    selector: dict
    split_by: str | None
    source: bool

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
            if selected == self.source:
                if any(pd.isna(v) for v in key):
                    raise ValueError(f"Missing observation value in partition {cols}: {key}")
                keys.append(key)
        return keys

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
                side = "source" if self.source else "target"
                raise ValueError(
                    f"Multiple eligible partitions for {side} group {group} in split {split!r}: "
                    f"{eligible[group]} and {key}. Use a boolean source column or separate groups."
                )
            eligible[group] = key
        return dict.fromkeys(eligible.values(), 1.0)


def selector_values(source: Source | None) -> dict:
    return {source: True} if isinstance(source, str) else ({} if source is None else source)
