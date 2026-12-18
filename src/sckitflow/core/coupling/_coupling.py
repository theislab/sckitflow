from functools import partial
from typing import Literal, overload

import ot as pot
import torch
from ot.gromov import gwggrad, init_matrix

from sckitflow.core._types import (
    CostFN,
    LinCouplingMethod,
    QuadCouplingMethod,
    ScaleMethod,
    TensorLike,
)
from sckitflow.core._utils import to_torch_tensor


def _at_least_float32(x: torch.Tensor) -> torch.Tensor:
    return x.to(dtype=torch.promote_types(x.dtype, torch.float32))


def _sanitize_coupling_matrix(
    coupling_matrix: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Checks a coupling matrix for numerical issues and applies safe fallbacks.

    :param coupling_matrix: Coupling matrix to be checked for numerical stability.
    :type coupling_matrix: class:`torch.Tensor`

    :param eps: Threshold below which the sum of the coupling matrix is considered
        numerically zero.
    :type eps: float

    Returns
    -------
    torch.Tensor
        A numerically stable coupling matrix.
    """
    # Branchless, so the check stays on device: a non-finite or all-zero plan falls back to uniform, and the batch
    # is then matched at random (logged as `coupling_fallback`). Scale the cost (`scale_cost='mean'`) or raise
    # `epsilon` if that happens.
    return torch.where(
        degenerate_plan(coupling_matrix, eps),
        torch.full_like(coupling_matrix, 1 / coupling_matrix.numel()),
        coupling_matrix,
    )


def degenerate_plan(coupling_matrix: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Whether a plan is non-finite or all zero, so matching falls back to random pairs; a 0-d bool tensor on device."""
    return ~torch.isfinite(coupling_matrix).all() | (coupling_matrix.sum().abs() < eps)


def _scale_distance_matrix(
    distance_matrix: TensorLike,
    scale_method: ScaleMethod,
) -> TensorLike:
    """
    Scale a distance matrix according to a given method.

    Parameters
    ----------
    distance_matrix : TensorLike
        The distance matrix to be scaled.
    scale_method : {"mean", "max", "median"} or float
        Scaling strategy. If a float is provided, the matrix is divided
        by this value directly.

    Returns
    -------
    TensorLike
        The scaled distance matrix.
    """
    if isinstance(scale_method, float):
        if scale_method == 0.0:
            msg = "`scale_method` m`ust be non-zero when given as a float."
            raise ValueError(msg)
        return distance_matrix / scale_method

    if scale_method == "mean":
        denom = distance_matrix.mean()
    elif scale_method == "max":
        denom = distance_matrix.max()
    elif scale_method == "median":
        denom = distance_matrix.median()
    else:
        # Should be unreachable due to typing
        msg = f"Unknown scale_method: {scale_method}"
        raise ValueError(msg)

    # a zero denominator is not checked, as that would sync with the host; the non-finite plan it gives falls back to uniform
    return distance_matrix / denom


def _select_indices(
    coupling_matrix: torch.Tensor, size: int, *, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples matching indices from a coupling matrix.

    Draws index pairs i.i.d. from the normalized coupling matrix, with replacement, and returns the
    corresponding source and target indices. Drawing without replacement would not follow the plan: each draw
    renormalizes the remaining mass, pulling pair frequencies toward uniform.

    As in ott-jax's ``sample_joint``, inverse CDF sampling avoids ``torch.multinomial``'s limit of 2**24
    categories. Drawing a row and then a column keeps small probabilities that a single float32 cumulative
    sum over a large flattened plan would round away.

    :param coupling_matrix: Optimal transport coupling matrix encoding
        matching probabilities between source and target samples.
    :type coupling_matrix: class:`torch.Tensor`

    :param size: Number of index pairs to sample from the coupling matrix.
    :type size: int

    :param generator: Generator the matched indices are drawn from, on the inputs' device.
    :type generator: class:`torch.Generator`

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        A tuple containing:

        - An array of sampled source indices.
        - An array of sampled target indices.

        The two arrays have identical length equal to ``size``.
    """
    # Promote before the uniform fallback, whose entries can underflow in float16.
    plan = _sanitize_coupling_matrix(_at_least_float32(coupling_matrix))
    row_cdf = _row_cdf(plan)
    u = torch.rand(size, generator=generator, device=plan.device, dtype=row_cdf.dtype) * row_cdf[-1]
    src = torch.searchsorted(row_cdf, u, right=True).clamp_(max=plan.shape[0] - 1)

    col_cdf = _column_cdf(plan, src)
    v = torch.rand(size, 1, generator=generator, device=plan.device, dtype=col_cdf.dtype) * col_cdf[:, -1:]
    tgt = torch.searchsorted(col_cdf, v, right=True).squeeze(1).clamp_(max=plan.shape[1] - 1)
    return src, tgt


def _row_cdf(plan: torch.Tensor) -> torch.Tensor:
    return plan.sum(1).cumsum(0)


def _column_cdf(plan: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    # Advanced indexing copies the rows, so reuse that buffer for the CDF.
    return plan[src].cumsum_(1)


# TODO(POT): contribute upstream to `ot.bregman.sinkhorn_log`, then call it again instead of this loop: (1) a dtype-aware
#  default `stopThr`, as 1e-9 is never reached in float32 and every solve runs to `numItermax`; (2) a convergence
#  check from the change of the potentials, without building the n x m plan every 10th iteration; (3) an optional
#  fused logsumexp in the backend (here `torch.compile` of `_half_step`).
@torch.compile(dynamic=False)
def _half_step(h: torch.Tensor, C: torch.Tensor, log_w: torch.Tensor, reg: float, fi: float) -> torch.Tensor:
    """One log-domain Sinkhorn update of the potential on the rows of ``C``, fused into one pass over ``C``."""
    return reg * (log_w - fi * torch.logsumexp((h[None, :] - C) / reg, dim=1))


def _sinkhorn_log(
    a: torch.Tensor,
    b: torch.Tensor,
    M: torch.Tensor,
    *,
    reg: float,
    reg_m: float = float("inf"),
    numItermax: int = 1000,
    stopThr: float = 1e-4,
) -> torch.Tensor:
    """Log-domain Sinkhorn, balanced (``reg_m=inf``, POT's ``sinkhorn_log``) or unbalanced (KL, reference ``a b^T``).

    Each half-step is one fused, compiled reduction over the rows of ``M`` or of a contiguous copy of ``M.T``, and
    the plan is built once, at the end. Every 10th iteration it stops once the mean of ``|exp((f - f_new) / reg) -
    1|`` over the rows is below ``stopThr``: for a balanced solve that is the mean relative error of the row
    marginals, for an unbalanced one the relative change of the row scaling.
    """
    fi = 1.0 if reg_m == float("inf") else reg_m / (reg_m + reg)
    reg, M = float(reg), M.contiguous()
    MT = M.T.contiguous()  # so the column update also reduces over rows
    # the unbalanced reference measure `a b^T`, folded into the potentials so both solves share `_half_step`
    log_a, log_b = a.log(), b.log()
    f, g = reg * log_a, reg * log_b
    for i in range(numItermax):
        f_new = _half_step(g, M, log_a, reg, fi)
        converged = i % 10 == 9 and ((f - f_new) / reg).expm1().abs().mean() < stopThr  # syncs every 10th only
        f = f_new
        if converged:
            break
        g = _half_step(f, MT, log_b, reg, fi)
    return ((f[:, None] + g[None, :] - M) / reg).exp()


def _entropic_gromov_wasserstein_log(
    C1: torch.Tensor,
    C2: torch.Tensor,
    M: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    epsilon: float,
    max_iter: int,
    tol: float,
    **inner,
) -> torch.Tensor:
    """POT's ``entropic_fused_gromov_wasserstein`` with its inner Sinkhorn solves in the log domain.

    Projected gradient, square loss, uniform marginals, as POT; it does not underflow at small ``epsilon``. Without
    ``M`` and with ``alpha=1``: POT's ``entropic_gromov_wasserstein``. ``inner``: POT's ``sinkhorn`` arguments
    (``numItermax``, ``stopThr``).
    """
    # POT up to 0.9.8dev hard-codes `method="sinkhorn"` for these inner solves; switch back once it takes a method
    nx = pot.backend.get_backend(C1, C2)
    p = torch.full((C1.shape[0],), 1 / C1.shape[0], dtype=C1.dtype, device=C1.device)
    q = torch.full((C2.shape[0],), 1 / C2.shape[0], dtype=C2.dtype, device=C2.device)
    terms = [init_matrix(C1, C2, p, q, "square_loss", nx)]
    if not (torch.allclose(C1, C1.T, atol=1e-10) and torch.allclose(C2, C2.T, atol=1e-10)):
        terms.append(init_matrix(C1.T, C2.T, p, q, "square_loss", nx))  # as POT: the mean of both gradients
    plan = p[:, None] * q[None, :]
    for i in range(max_iter):
        grad = sum(gwggrad(*t, plan, nx) for t in terms) / len(terms)
        cost = alpha * grad if M is None else alpha * grad + (1 - alpha) * M
        previous, plan = plan, pot.sinkhorn(p, q, cost, epsilon, method="sinkhorn_log", **inner)
        if i % 10 == 0 and torch.linalg.norm(plan - previous) <= tol:  # as POT: checked every 10th iteration
            break
    return plan


def independent_coupling(
    *,
    source_lin: TensorLike | None,
    target_lin: TensorLike | None,
    source_quad: TensorLike | None = None,
    target_quad: TensorLike | None = None,
    generator: torch.Generator,
    return_matrix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Matches the ``source`` and ``target`` groups and returns the respective indices.

    :param source: A tensor of values containing the data coming from the source distribution.
    :type source: class:`TensorLike`

    :param target: A tensor of values containing the data coming from the target distribution.
    :type target: class:`TensorLike`

    :param generator: Generator the permutations are drawn from.
    :type generator: class:`torch.Generator`

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        A tuple containing:

        - An array of randomly permuted indices into the source tensor.
        - An array of randomly permuted indices into the target tensor.

        The two arrays have identical length, equal to the minimum number of
        available samples in the source and target tensors.
    """
    # only the row counts matter, so either rep will do
    source = source_lin if source_lin is not None else source_quad
    target = target_lin if target_lin is not None else target_quad
    if source is None or target is None:
        raise ValueError("Independent coupling requires a source and a target representation, None found.")
    n = min(source.shape[0], target.shape[0])
    device = generator.device
    idxs = (
        torch.randperm(source.shape[0], generator=generator, device=device)[:n],
        torch.randperm(target.shape[0], generator=generator, device=device)[:n],
    )
    if return_matrix:  # the plan it samples from: uniform
        return *idxs, torch.full(
            (source.shape[0], target.shape[0]), 1 / (source.shape[0] * target.shape[0]), device=device
        )
    return idxs


@overload
def ot_linear_coupling(
    *,
    source_lin: TensorLike | None,
    target_lin: TensorLike | None,
    source_quad: TensorLike | None = None,
    target_quad: TensorLike | None = None,
    return_matrix: Literal[False] = False,
    cost_fn: CostFN | None = ...,
    method: LinCouplingMethod,
    scale_cost: ScaleMethod,
    num_iter_max: int | None,
    reg: float | None = None,
    reg_m: float | None = None,
    generator: torch.Generator,
    m: float | None = None,
    stop_thr: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def ot_linear_coupling(
    *,
    source_lin: TensorLike | None,
    target_lin: TensorLike | None,
    source_quad: TensorLike | None = None,
    target_quad: TensorLike | None = None,
    return_matrix: Literal[True] = True,
    cost_fn: CostFN | None = ...,
    method: LinCouplingMethod,
    scale_cost: ScaleMethod,
    num_iter_max: int | None,
    reg: float | None = None,
    reg_m: float | None = None,
    generator: torch.Generator,
    m: float | None = None,
    stop_thr: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def ot_linear_coupling(
    *,
    source_lin: TensorLike | None,
    target_lin: TensorLike | None,
    source_quad: TensorLike | None = None,
    target_quad: TensorLike | None = None,
    return_matrix: bool = False,
    cost_fn: CostFN | None = None,
    method: LinCouplingMethod,
    scale_cost: ScaleMethod,
    num_iter_max: int | None,
    reg: float | None = None,
    reg_m: float | None = None,
    generator: torch.Generator,
    m: float | None = None,
    stop_thr: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Matches the ``source`` and ``target`` groups and returns the respective indices
    using an optimal transport-based linear coupling.

    ``"sinkhorn"`` and ``"unbalanced"`` run sckitflow's fused log-domain Sinkhorn in torch; ``"exact"`` and
    ``"partial"`` delegate the solve to POT, so they follow the installed POT version.
    The fused solvers use at least float32 for cost normalization, potentials and the returned plan.

    :param source: A tensor of values containing the data coming from the source distribution.
    :type source: class:`TensorLike`

    :param target: A tensor of values containing the data coming from the target distribution.
    :type target: class:`TensorLike`

    :param cost_fn: A callable used to compute the pairwise cost matrix between source and
        target samples. If ``None``, the squared Euclidean distance is used.
    :type cost_fn: class:`CostFN`, optional

    :param scale_cost: Method used to scale the cost matrix. Can be a scalar value or one of
        ``"mean"``, ``"max"``, or ``"median"``.
    :type scale_cost: class:`ScaleMethod`

    :param method: Optimal transport solver to use: ``"exact"``, ``"sinkhorn"``, ``"partial"`` or ``"unbalanced"``.
    :type method: class:`LinCouplingMethod`

    :param reg: Entropic regularization, required by every method but ``"exact"``.
    :type reg: float, optional

    :param reg_m: Marginal relaxation, required by ``"unbalanced"``.
    :type reg_m: float, optional

    :param return_matrix: If ``True``, also return the optimal transport coupling matrix.
    :type return_matrix: bool

    :param generator: Generator the matched indices are drawn from, on the inputs' device.
    :type generator: class:`torch.Generator`

    :param m: Transported mass, used only by ``"partial"``. ``None`` is the solver's default.
    :type m: float, optional

    :param num_iter_max: Maximum number of iterations (POT's ``numItermax``). ``None`` is the solver's default,
        1000 for the entropic solvers.
    :type num_iter_max: int, optional

    :param stop_thr: For ``"sinkhorn"`` and ``"unbalanced"``: the mean relative error of the row marginals at which
        the solve stops (for ``"unbalanced"``, the relative change of the row scaling), checked every 10th
        iteration. ``None`` is 1e-4, which float32 reaches, unlike POT's ``1e-9``. For ``"partial"``: POT's
        ``stopThr``, ``None`` its default. Not taken by ``"exact"``.
    :type stop_thr: float, optional

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        A tuple containing the indices of matched samples in the source and target tensors.

    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        If ``return_matrix`` is ``True``, also returns the optimal transport coupling matrix
        computed between the source and target distributions.
    """  # noqa
    if source_lin is None or target_lin is None:
        raise ValueError("Linear coupling requires linear source and target representations, None found.")

    # moving arrays to torch tensors
    source_lin = to_torch_tensor(source_lin)
    target_lin = to_torch_tensor(target_lin)

    # flattening tensors
    source_lin = torch.flatten(source_lin, start_dim=1)
    target_lin = torch.flatten(target_lin, start_dim=1)
    fused = method in ("sinkhorn", "unbalanced")
    if cost_fn is None:
        if fused:
            source_lin, target_lin = _at_least_float32(source_lin), _at_least_float32(target_lin)
        distance_matrix = torch.cdist(source_lin, target_lin) ** 2
    else:
        distance_matrix = cost_fn(source_lin, target_lin)
    if fused:
        # Normalize and construct the marginals in the solver's working precision.
        distance_matrix = _at_least_float32(distance_matrix)
    # normalization of cost
    distance_matrix = _scale_distance_matrix(distance_matrix, scale_method=scale_cost).detach()
    # uniform weights on the cost's device and dtype, so POT's torch backend solves there
    n_src, n_tgt = distance_matrix.shape
    src_weights = distance_matrix.new_full((n_src,), 1 / n_src)
    tgt_weights = distance_matrix.new_full((n_tgt,), 1 / n_tgt)

    if method != "exact" and reg is None:
        msg = f"{method=} requires `reg` to be a `float`, `None` found"
        raise ValueError(msg)
    opts = {k: v for k, v in {"numItermax": num_iter_max, "stopThr": stop_thr}.items() if v is not None}
    if method == "exact":
        ot_fn = partial(pot.emd, **opts)
    elif method == "sinkhorn":
        ot_fn = partial(_sinkhorn_log, reg=reg, **opts)
    elif method == "partial":
        # a tensor `m`, as POT 0.9.7's log-domain partial solver takes `torch.log` of it
        m = None if m is None else distance_matrix.new_tensor(m)
        ot_fn = partial(pot.partial.entropic_partial_wasserstein, reg=reg, m=m, method="sinkhorn_log", **opts)
    elif method == "unbalanced":
        if reg_m is None:
            msg = f"{method=} requires `reg_m` to be a `float`, `None` found"
            raise ValueError(msg)
        # POT up to 0.9.8dev has no log-domain unbalanced solver
        ot_fn = partial(_sinkhorn_log, reg=reg, reg_m=reg_m, **opts)
    else:
        msg = f"{method=} is not found, please specify a custom `method` in `ot_fn`"
        raise ValueError(msg)

    # computing coupling matrix
    coupling_matrix = ot_fn(src_weights, tgt_weights, distance_matrix)
    source_idxs, target_idxs = _select_indices(
        coupling_matrix=coupling_matrix, size=source_lin.shape[0], generator=generator
    )
    if return_matrix:
        return source_idxs, target_idxs, coupling_matrix
    return source_idxs, target_idxs


@overload
def ot_quadratic_coupling(
    *,
    source_lin: TensorLike | None = ...,
    target_lin: TensorLike | None = ...,
    source_quad: TensorLike | None = ...,
    target_quad: TensorLike | None = ...,
    return_matrix: Literal[False] = False,
    cost_fn: CostFN | None = ...,
    method: QuadCouplingMethod,
    scale_cost: ScaleMethod,
    generator: torch.Generator,
    epsilon: float,
    max_iter: int,
    tol: float,
    alpha: float | None = None,
    inner_num_iter_max: int | None = None,
    inner_stop_thr: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def ot_quadratic_coupling(
    *,
    source_lin: TensorLike | None = ...,
    target_lin: TensorLike | None = ...,
    source_quad: TensorLike | None = ...,
    target_quad: TensorLike | None = ...,
    return_matrix: Literal[True] = True,
    cost_fn: CostFN | None = ...,
    method: QuadCouplingMethod,
    scale_cost: ScaleMethod,
    generator: torch.Generator,
    epsilon: float,
    max_iter: int,
    tol: float,
    alpha: float | None = None,
    inner_num_iter_max: int | None = None,
    inner_stop_thr: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def ot_quadratic_coupling(
    *,
    source_lin: TensorLike | None = None,
    target_lin: TensorLike | None = None,
    source_quad: TensorLike | None = None,
    target_quad: TensorLike | None = None,
    return_matrix: bool = False,
    cost_fn: CostFN | None = None,
    method: QuadCouplingMethod,
    scale_cost: ScaleMethod,
    generator: torch.Generator,
    epsilon: float,
    max_iter: int,
    tol: float,
    alpha: float | None = None,
    inner_num_iter_max: int | None = None,
    inner_stop_thr: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Matches source and target groups using an optimal transport-based quadratic coupling (Gromov-Wasserstein or fused Gromov-Wasserstein) and returns the respective indices.

    POT's projected-gradient solver, run here so that its inner Sinkhorn solves use POT's log-domain ``sinkhorn``;
    their defaults follow the installed POT version.

    :param source_quad: A tensor containing pairwise relationships within the source
        distribution (source-source structure).
    :type source_quad: class:`TensorLike`

    :param target_quad: A tensor containing pairwise relationships within the target
        distribution (target-target structure).
    :type target_quad: class:`TensorLike`

    :param return_matrix: If ``True``, also return the quadratic optimal transport coupling matrix.
    :type return_matrix: bool

    :param source_lin: Optional source cross-domain features used
        for fused Gromov-Wasserstein.
    :type source_lin: class:`TensorLike`

    :param target_lin: Optional target cross-domain features used
        for fused Gromov-Wasserstein.
    :type target_lin: class:`TensorLike`

    :param cost_fn: A callable used to compute pairwise cost matrices. If ``None``, the squared
        Euclidean distance is used.
    :type cost_fn: class:`CostFN`, optional

    :param scale_cost: Method used to scale the cost matrices. Can be a scalar value or one of
        ``"mean"``, ``"max_cost"``, or ``"median"``.
    :type scale_cost: class:`ScaleMethod`

    :param method: Quadratic optimal transport solver to use: ``"entropic_gromov_wasserstein"`` or
        ``"entropic_fused_gromov_wasserstein"``.
    :type method: class:`QuadCouplingMethod`

    :param generator: Generator the matched indices are drawn from, on the inputs' device.
    :type generator: class:`torch.Generator`

    :param epsilon: Entropic regularization.
    :type epsilon: float

    :param alpha: Trade-off between the quadratic and linear terms, required by the fused solver.
    :type alpha: float, optional

    :param max_iter: Maximum number of outer iterations.
    :type max_iter: int

    :param tol: Stopping tolerance.
    :type tol: float

    :param inner_num_iter_max: POT's ``numItermax`` of the inner Sinkhorn solves. ``None`` is the solver's default.
    :type inner_num_iter_max: int, optional

    :param inner_stop_thr: POT's ``stopThr`` of the inner Sinkhorn solves. ``None`` is the solver's default, which
        float32 may never reach, running every solve to ``numItermax``.
    :type inner_stop_thr: float, optional

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        A tuple containing the indices of matched samples in the source and target distributions.

    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        If ``return_matrix`` is ``True``, also returns the quadratic optimal transport coupling
        matrix computed between the source and target distributions.
    """
    # check that quadratic terms were passed
    if source_quad is None:
        msg = "Quadratic coupling requires quadratic source representation, None found."
        raise ValueError(msg)
    if target_quad is None:
        msg = "Quadratic coupling requires quadratic target representation, None found."
        raise ValueError(msg)

    cost_fn = cost_fn or (lambda source, target: torch.cdist(source, target) ** 2)

    # moving arrays to torch tensors
    source_quad = to_torch_tensor(source_quad)
    target_quad = to_torch_tensor(target_quad)

    # No linear term under pure Gromov-Wasserstein.
    source_lin = to_torch_tensor(source_lin) if source_lin is not None else None
    target_lin = to_torch_tensor(target_lin) if target_lin is not None else None

    if source_lin is not None and target_lin is not None:
        distance_matrix_lin = cost_fn(source_lin, target_lin)
        distance_matrix_lin = _scale_distance_matrix(distance_matrix=distance_matrix_lin, scale_method=scale_cost)
    else:
        distance_matrix_lin = None

    # computing cost matrix
    distance_matrix_source_quad = cost_fn(source_quad, source_quad)
    distance_matrix_target_quad = cost_fn(target_quad, target_quad)
    distance_matrix_source_quad = _scale_distance_matrix(
        distance_matrix=distance_matrix_source_quad, scale_method=scale_cost
    )
    distance_matrix_target_quad = _scale_distance_matrix(
        distance_matrix=distance_matrix_target_quad, scale_method=scale_cost
    )

    inner = {"numItermax": inner_num_iter_max, "stopThr": inner_stop_thr}
    opts = {"epsilon": epsilon, "max_iter": max_iter, "tol": tol, **{k: v for k, v in inner.items() if v is not None}}
    if method == "entropic_gromov_wasserstein":
        ot_fn = partial(_entropic_gromov_wasserstein_log, **opts)
        # computing coupling matrix
        coupling_matrix = ot_fn(
            C1=distance_matrix_source_quad,
            C2=distance_matrix_target_quad,
        )
    elif method == "entropic_fused_gromov_wasserstein":
        if distance_matrix_lin is None:
            msg = f"{method=} requires `source_lin` and `target_lin`, `None` found"
            raise ValueError(msg)
        if alpha is None:
            msg = f"{method=} requires `alpha` to be a `float`, `None` found"
            raise ValueError(msg)
        ot_fn = partial(_entropic_gromov_wasserstein_log, alpha=alpha, **opts)
        # computing coupling matrix
        coupling_matrix = ot_fn(
            C1=distance_matrix_source_quad,
            C2=distance_matrix_target_quad,
            M=distance_matrix_lin,
        )
    else:
        msg = f"{method=} is not found, please specify a custom `method` in `ot_fn`"
        raise ValueError(msg)
    coupling_matrix = coupling_matrix.detach()
    source_idxs, target_idxs = _select_indices(
        coupling_matrix=coupling_matrix, size=source_quad.shape[0], generator=generator
    )
    if return_matrix:
        return source_idxs, target_idxs, coupling_matrix
    return source_idxs, target_idxs
