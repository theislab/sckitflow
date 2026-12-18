"""Portable configs for the couplings a `Matcher` pairs a batch with.

Each config only binds its fields to a coupling function. Sinkhorn and unbalanced Sinkhorn are solved by
sckitflow's fused log-domain loop in torch; the other linear solvers, and Sinkhorn with ``backend="pot"``,
delegate to POT, so what they accept and the couplings they return depend on the installed POT version.

There is one config per solver, holding only the fields that solver reads, so a setting it would
ignore fails validation as an unknown field.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import ClassVar

from modelbinder.registry import ComponentConfig, component

from sckitflow.core._types import EntropicBackend, MatchFn, MatchFnOut, ScaleMethod
from sckitflow.core.coupling._coupling import independent_coupling, ot_linear_coupling, ot_quadratic_coupling

__all__ = [
    "CouplingConfig",
    "IndependentCouplingConfig",
    "ExactCouplingConfig",
    "SinkhornCouplingConfig",
    "PartialCouplingConfig",
    "UnbalancedCouplingConfig",
    "GromovWassersteinCouplingConfig",
    "FusedGromovWassersteinCouplingConfig",
]


class CouplingConfig(ComponentConfig):
    """Family base for the couplings. ``build`` binds ``method`` and every field to ``fn`` as keyword arguments.

    Field defaults must equal ``fn``'s, which the tests check.
    """

    fn: ClassVar[Callable[..., MatchFnOut]]
    method: ClassVar[str | None] = None

    def build(self) -> MatchFn:
        kwargs = dict(self)
        if self.method is not None:
            kwargs["method"] = self.method
        return partial(type(self).fn, **kwargs)


@component("sckitflow.coupling.independent")
class IndependentCouplingConfig(CouplingConfig):
    """Random pairs; needs no coupling rep."""

    fn = independent_coupling


class _LinearCouplingConfig(CouplingConfig):
    """Linear optimal transport, see `ot_linear_coupling` for the fields."""

    fn = ot_linear_coupling

    scale_cost: ScaleMethod = "mean"
    num_iter_max: int | None = None


@component("sckitflow.coupling.pot.exact")
class ExactCouplingConfig(_LinearCouplingConfig):
    """Exact linear optimal transport, POT's ``emd``.

    ``num_iter_max`` ``None`` is POT's ``numItermax=100000``, which a batch of 8192 cells per side hits every time:
    POT then returns the permutation it has, which on real data (16 markers, cost scaled by its mean) cost 13% more
    than the optimum, more than Sinkhorn's plan at ``reg=0.01``. With a cap it does not hit, it reaches the optimum
    in about 26 s per batch on one CPU thread, against 4.7 s capped.
    """

    method = "exact"


class _EntropicCouplingConfig(_LinearCouplingConfig):
    reg: float = 0.5
    # see `ot_linear_coupling`: for sinkhorn and unbalanced the mean relative marginal error, `None` is 1e-3
    stop_thr: float | None = None


@component("sckitflow.coupling.pot.sinkhorn")
class SinkhornCouplingConfig(_EntropicCouplingConfig):
    """Entropic linear optimal transport in the log domain.

    ``backend="torch"`` is sckitflow's fused loop, ``"pot"`` POT's ``sinkhorn_log``; same plan, see
    `ot_linear_coupling`.
    """

    method = "sinkhorn"

    backend: EntropicBackend = "torch"


@component("sckitflow.coupling.pot.partial")
class PartialCouplingConfig(_EntropicCouplingConfig):
    """Entropic partial linear optimal transport, POT's ``entropic_partial_wasserstein``."""

    method = "partial"

    m: float | None = None


@component("sckitflow.coupling.pot.unbalanced")
class UnbalancedCouplingConfig(_EntropicCouplingConfig):
    """Entropic unbalanced linear optimal transport, POT's ``sinkhorn_knopp_unbalanced`` in the log domain.

    Solved by sckitflow's fused loop, as POT has no log-domain unbalanced solver.
    """

    method = "unbalanced"

    reg_m: float = 1.0


class _QuadraticCouplingConfig(CouplingConfig):
    """Quadratic optimal transport, see `ot_quadratic_coupling` for the fields."""

    fn = ot_quadratic_coupling

    # Scaled like the linear couplings: unscaled squared distances make the entropic solver underflow to an
    # all-zero plan on float32 data.
    scale_cost: ScaleMethod = "mean"
    epsilon: float = 1.0
    max_iter: int = 1000
    tol: float = 1e-9
    inner_num_iter_max: int | None = None
    inner_stop_thr: float | None = None


@component("sckitflow.coupling.pot.gromov_wasserstein")
class GromovWassersteinCouplingConfig(_QuadraticCouplingConfig):
    """Entropic Gromov-Wasserstein, POT's ``entropic_gromov_wasserstein`` with log-domain inner solves."""

    method = "entropic_gromov_wasserstein"


@component("sckitflow.coupling.pot.fused_gromov_wasserstein")
class FusedGromovWassersteinCouplingConfig(_QuadraticCouplingConfig):
    """Entropic fused Gromov-Wasserstein, POT's ``entropic_fused_gromov_wasserstein`` with log-domain inner solves."""

    method = "entropic_fused_gromov_wasserstein"

    alpha: float = 0.5
