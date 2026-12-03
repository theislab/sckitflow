"""How often a training batch comes from each group: :class:`LeafWeightingConfig` and its members.

A *leaf* is one value tuple over :attr:`~sckitflow.data.DataManager.group_cols`, the groups and then the categorical
conditions. The training loader draws each batch from one leaf, with a probability proportional to its weight; a leaf
of weight 0 is never drawn. Configs are frozen and hold no callables, so a model's spec keeps its weighting. Add a
member with ``@component(type_id)`` on a subclass that implements :meth:`LeafWeightingConfig.weights`.
"""

from __future__ import annotations

from collections.abc import Sequence

from modelbinder.registry import Component, component
from pydantic import NonNegativeFloat

__all__ = [
    "GroupShareWeightingConfig",
    "GroupUniformWeightingConfig",
    "LeafWeightingConfig",
    "UniformWeightingConfig",
]


class LeafWeightingConfig(Component):
    """Family base: a weight for each leaf the training loader draws from."""

    def weights(self, leaves: Sequence[tuple], group_cols: Sequence[str]) -> dict[tuple, float]:
        """``{leaf: weight}`` for every leaf, a leaf being a value tuple over ``group_cols``."""
        raise NotImplementedError


@component("leaf_weighting.uniform")
class UniformWeightingConfig(LeafWeightingConfig):
    """Every leaf is equally likely: the default."""

    def weights(self, leaves: Sequence[tuple], group_cols: Sequence[str]) -> dict[tuple, float]:
        return dict.fromkeys(leaves, 1.0)


def _groups(leaves: Sequence[tuple], group_cols: Sequence[str], by: Sequence[str]) -> dict[str, list[tuple]]:
    """The leaves by their values in the ``by`` columns, keyed ``"value1|value2"``."""
    if missing := [c for c in by if c not in group_cols]:
        raise ValueError(f"leaf weighting groups by {missing}, which are not group columns {list(group_cols)}.")
    positions = [list(group_cols).index(c) for c in by]
    groups: dict[str, list[tuple]] = {}
    for leaf in leaves:
        groups.setdefault("|".join(str(leaf[i]) for i in positions), []).append(leaf)
    return groups


@component("leaf_weighting.group_uniform")
class GroupUniformWeightingConfig(LeafWeightingConfig):
    """The same total weight for every value of ``by`` (e.g. every dataset), uniform over its leaves."""

    by: tuple[str, ...]
    """Group columns whose values share the weight equally."""

    def weights(self, leaves: Sequence[tuple], group_cols: Sequence[str]) -> dict[tuple, float]:
        groups = _groups(leaves, group_cols, self.by)
        return {leaf: 1.0 / (len(groups) * len(members)) for members in groups.values() for leaf in members}


@component("leaf_weighting.group_share")
class GroupShareWeightingConfig(LeafWeightingConfig):
    """A fixed share of the batches for named values of ``by``, the rest shared by every other leaf.

    Within a named value its leaves are uniform. Replay, for example: ``by: [dataset]``, ``shares: {tahoe: 0.7}``,
    ``rest: 0.3`` draws 70% of the batches from Tahoe and 30% from every other dataset. A named value absent from
    the data takes nothing.
    """

    by: tuple[str, ...]
    """Group columns whose values are named in :attr:`shares`."""
    shares: dict[str, NonNegativeFloat]
    """Share per value of ``by``, as ``"value"`` or ``"value1|value2"`` for several columns."""
    rest: NonNegativeFloat = 0.0
    """Share of every leaf whose value is not named; 0 leaves them out."""

    def weights(self, leaves: Sequence[tuple], group_cols: Sequence[str]) -> dict[tuple, float]:
        groups = _groups(leaves, group_cols, self.by)
        out = {leaf: self.shares[g] / len(m) for g, m in groups.items() if g in self.shares for leaf in m}
        other = [leaf for g, m in groups.items() if g not in self.shares for leaf in m]
        return out | dict.fromkeys(other, self.rest / len(other) if other else 0.0)
