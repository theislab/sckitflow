import warnings

import numpy as np
import ot as pot
import pytest
import torch
from pydantic import ValidationError
from scipy.stats import chisquare

from sckitflow.core.coupling import (
    CouplingConfig,
    FusedGromovWassersteinCouplingConfig,
    GromovWassersteinCouplingConfig,
)

pytest.importorskip("ot")

from sckitflow.core.coupling import (
    independent_coupling,
    ot_linear_coupling,
    ot_quadratic_coupling,
)
from sckitflow.core.coupling._coupling import (
    _column_cdf,
    _entropic_gromov_wasserstein_log,
    _row_cdf,
    _sanitize_coupling_matrix,
    _scale_distance_matrix,
    _select_indices,
    _sinkhorn_log,
)

# The coupling functions take their settings without defaults; the configs hold those.
LIN = {"num_iter_max": None, "reg": 0.5, "reg_m": 1.0}
# loose tolerances: at POT's defaults (inner stopThr=1e-9) float32 never converges and every solve hits the caps
QUAD = {"scale_cost": 1.0, "epsilon": 1.0, "max_iter": 100, "tol": 1e-5, "alpha": 0.5, "inner_stop_thr": 1e-5}


@pytest.fixture
def small_tensors():
    source = torch.rand(5, 3)
    target = torch.rand(6, 3)
    return source, target


# ===============================================================
# Tests for independent_coupling
# ===============================================================
def test_independent_coupling_returns_indices(small_tensors):
    source, target = small_tensors
    src_idx, tgt_idx = independent_coupling(
        source_lin=source, target_lin=target, generator=torch.Generator().manual_seed(0)
    )

    # Basic type and shape checks
    assert isinstance(src_idx, torch.Tensor)
    assert isinstance(tgt_idx, torch.Tensor)
    assert src_idx.ndim == 0 or src_idx.ndim == 1
    assert tgt_idx.ndim == 0 or tgt_idx.ndim == 1
    assert len(src_idx) == len(tgt_idx)
    assert (src_idx >= 0).all() and (src_idx < len(source)).all()
    assert (tgt_idx >= 0).all() and (tgt_idx < len(target)).all()


def test_independent_coupling_reproducibility(small_tensors):
    """Ensure deterministic behavior if the generator is seeded."""
    source, target = small_tensors
    idx1 = independent_coupling(source_lin=source, target_lin=target, generator=torch.Generator().manual_seed(42))
    idx2 = independent_coupling(source_lin=source, target_lin=target, generator=torch.Generator().manual_seed(42))
    assert all(torch.equal(a, b) for a, b in zip(idx1, idx2, strict=True))


# ===============================================================
# Tests for ot_linear_coupling
# ===============================================================
@pytest.mark.parametrize("method", ["exact", "sinkhorn"])
def test_ot_linear_coupling_basic(method, small_tensors):
    source, target = small_tensors
    src_idx, tgt_idx = ot_linear_coupling(
        source_lin=source,
        target_lin=target,
        method=method,
        scale_cost="mean",
        generator=torch.Generator().manual_seed(0),
        **LIN,
    )

    assert isinstance(src_idx, torch.Tensor)
    assert isinstance(tgt_idx, torch.Tensor)
    assert len(src_idx) == len(source)
    assert len(tgt_idx) == len(source)
    assert (src_idx >= 0).all() and (src_idx < len(source)).all()
    assert (tgt_idx >= 0).all() and (tgt_idx < len(target)).all()


# partial converges slower at small reg, so it gets more iterations
@pytest.mark.parametrize(("method", "num_iter_max"), [("sinkhorn", None), ("partial", 10000)])
def test_entropic_couplings_stay_finite_at_small_reg(method, num_iter_max):
    gen = torch.Generator().manual_seed(0)
    source, target = torch.randn(256, 10, generator=gen), torch.randn(256, 10, generator=gen) + 0.5
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        *_, plan = ot_linear_coupling(
            source_lin=source,
            target_lin=target,
            method=method,
            scale_cost="median",
            num_iter_max=num_iter_max,
            reg=0.01,
            generator=gen,
            return_matrix=True,
        )
    assert not [w for w in record if "numerical errors" in str(w.message).lower()]
    assert torch.isfinite(plan).all()
    torch.testing.assert_close(plan.sum(1), torch.full((256,), 1 / 256), rtol=1e-3, atol=0)


def test_unbalanced_coupling_matches_pots_float64_plan_on_float32_at_small_reg():
    gen = torch.Generator().manual_seed(0)
    source, target = torch.randn(256, 10, generator=gen), torch.randn(256, 10, generator=gen) + 0.5
    cost = (torch.cdist(source, target) ** 2).double()
    cost = cost / cost.median()
    a = torch.full((256,), 1 / 256, dtype=torch.float64)
    # POT's Sinkhorn-Knopp still solves reg 0.01 in float64, and gives an all-zero plan in float32
    expected = pot.unbalanced.sinkhorn_knopp_unbalanced(a, a, cost, 0.01, 1.0)
    # tight threshold: at 1e-3 the plan is off by 5e-4 of its mass, a few entries by 5%
    plan = _sinkhorn_log(a.float(), a.float(), cost.float(), reg=0.01, reg_m=1.0, stopThr=1e-6)
    torch.testing.assert_close(plan.double() * 256**2, expected * 256**2, atol=2e-3, rtol=0)


def _median_cost(n_src, n_tgt, dtype=torch.float64):
    gen = torch.Generator().manual_seed(0)
    source, target = torch.randn(n_src, 10, generator=gen), torch.randn(n_tgt, 10, generator=gen) + 0.5
    cost = (torch.cdist(source, target) ** 2).to(dtype)
    return cost / cost.median()


@pytest.mark.parametrize("reg", [0.05, 0.01])
def test_fused_sinkhorn_is_pots_sinkhorn_log(reg):
    cost = _median_cost(64, 80)  # not square, so the column update reads the transposed copy
    a, b = torch.full((64,), 1 / 64, dtype=cost.dtype), torch.full((80,), 1 / 80, dtype=cost.dtype)
    expected = pot.sinkhorn(a, b, cost, reg, method="sinkhorn_log", numItermax=100_000, stopThr=1e-13)
    plan = _sinkhorn_log(a, b, cost, reg=reg, numItermax=100_000, stopThr=1e-12)
    torch.testing.assert_close(plan, expected, atol=1e-12, rtol=1e-8)
    torch.testing.assert_close(plan.sum(1), a, atol=0, rtol=1e-10)
    torch.testing.assert_close(plan.sum(0), b, atol=0, rtol=1e-10)
    torch.testing.assert_close((plan * cost).sum(), (expected * cost).sum(), atol=0, rtol=1e-10)


def test_fused_sinkhorn_stops_at_its_threshold_on_float32(monkeypatch):
    import sckitflow.core.coupling._coupling as coupling

    steps = []
    half_step = coupling._half_step
    monkeypatch.setattr(coupling, "_half_step", lambda *args: steps.append(1) or half_step(*args))
    cost = _median_cost(256, 256, torch.float32)
    a = torch.full((256,), 1 / 256)
    *_, plan = ot_linear_coupling(
        source_lin=cost,  # any reps: the cost below is what the solver sees
        target_lin=cost,
        cost_fn=lambda *_: cost,
        method="sinkhorn",
        scale_cost=1.0,
        num_iter_max=None,
        reg=0.05,
        generator=torch.Generator().manual_seed(0),
        return_matrix=True,
    )
    # POT's float32 `stopThr=1e-9` would run all 1000 iterations; the default 1e-4 stops in a few dozen
    assert len(steps) < 200
    # stopped after a row update, so the rows are exact and the columns are within the threshold on average
    torch.testing.assert_close(plan.sum(1), a, atol=0, rtol=1e-5)
    assert (plan.sum(0) / a - 1).abs().mean() < 1e-4


@pytest.mark.parametrize("method", ["sinkhorn", "unbalanced"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_solver_promotes_low_precision_inputs(method, dtype, small_tensors):
    source, target = (x.to(dtype) for x in small_tensors)

    def solve(x, y):
        return ot_linear_coupling(
            source_lin=x,
            target_lin=y,
            method=method,
            scale_cost="mean",
            generator=torch.Generator().manual_seed(0),
            return_matrix=True,
            **LIN,
        )[2]

    torch.testing.assert_close(solve(source, target), solve(source.float(), target.float()))


def _large_sinkhorn_plan(reg):
    n = 8192
    gen = torch.Generator().manual_seed(0)
    source, target = (torch.randn(n, 16, generator=gen) for _ in range(2))
    source[: n // 2] += 0.6
    target[: n // 2] += 0.6
    cost = torch.cdist(source, target).square_()
    cost /= cost.mean()
    a = torch.full((n,), 1 / n)
    return _sinkhorn_log(a, a, cost, reg=reg)


@pytest.mark.slow
def test_large_sinkhorn_float32_marginals():
    plan = _large_sinkhorn_plan(reg=0.01)
    assert (plan.sum(1) * plan.shape[0] - 1).abs().max() < 1e-2
    # The solver finishes with a row update, so the residual error is mostly in the columns.
    assert (plan.sum(0) * plan.shape[1] - 1).abs().max() < 1e-2


def _gw_costs():
    gen = torch.Generator().manual_seed(0)
    xs, xt = torch.randn(256, 7, generator=gen), torch.randn(256, 12, generator=gen)
    ls, lt = torch.randn(256, 16, generator=gen), torch.randn(256, 16, generator=gen) + 0.3
    return [(c / c.median()).double() for c in (torch.cdist(*xy) ** 2 for xy in ((xs, xs), (xt, xt), (ls, lt)))]


GW = {"max_iter": 100, "tol": 1e-5, "stopThr": 1e-4, "numItermax": 10_000}


@pytest.mark.parametrize("fused", [False, True])
def test_gromov_wasserstein_log_is_pots_solver(fused):
    C1, C2, M = _gw_costs()
    if fused:
        expected = pot.gromov.entropic_fused_gromov_wasserstein(M, C1, C2, alpha=0.25, epsilon=0.1, **GW)
        plan = _entropic_gromov_wasserstein_log(C1, C2, M, alpha=0.25, epsilon=0.1, **GW)
    else:
        expected = pot.gromov.entropic_gromov_wasserstein(C1, C2, epsilon=0.1, **GW)
        plan = _entropic_gromov_wasserstein_log(C1, C2, epsilon=0.1, **GW)
    torch.testing.assert_close(plan, expected, atol=1e-9, rtol=1e-6)


@pytest.mark.parametrize("fused", [False, True])
def test_gromov_wasserstein_keeps_its_marginals_on_float32_with_far_out_cells(fused):
    # a few far-out cells, as real batches have: POT's plain Sinkhorn-Knopp inner solves underflow here at epsilon 0.1
    # and return a plan of almost no mass, finite, so the uniform fallback never sees it
    gen = torch.Generator().manual_seed(0)
    xs, xt = torch.randn(128, 7, generator=gen), torch.randn(128, 12, generator=gen)
    ls, lt = torch.randn(128, 16, generator=gen), torch.randn(128, 16, generator=gen) + 0.3
    for x in (xs, xt, ls, lt):
        x[:4] *= 4
    C1, C2, M = (c / c.median() for c in (torch.cdist(*xy) ** 2 for xy in ((xs, xs), (xt, xt), (ls, lt))))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "numerical errors|failed to produce")  # underflow
        plan = _entropic_gromov_wasserstein_log(
            C1,
            C2,
            *([M] if fused else []),
            alpha=0.25 if fused else 1.0,
            epsilon=0.1,
            max_iter=20,
            tol=1e-5,
            stopThr=1e-4,
        )
    assert torch.isfinite(plan).all()
    torch.testing.assert_close(plan.sum(1), torch.full((128,), 1 / 128), rtol=1e-3, atol=0)
    torch.testing.assert_close(plan.sum(0), torch.full((128,), 1 / 128), rtol=2e-2, atol=0)  # within stopThr


def test_ot_linear_coupling_invalid_method_raises(small_tensors):
    source, target = small_tensors
    with pytest.raises(ValueError):
        ot_linear_coupling(
            source_lin=source,
            target_lin=target,
            method="invalid",
            scale_cost="mean",
            generator=torch.Generator().manual_seed(0),
            **LIN,
        )


@pytest.mark.parametrize("scale_cost", ["mean", "max", "median", 1.0])
def test_ot_linear_coupling_scale_modes(scale_cost, small_tensors):
    source, target = small_tensors
    src_idx, tgt_idx = ot_linear_coupling(
        source_lin=source,
        target_lin=target,
        scale_cost=scale_cost,
        method="sinkhorn",
        generator=torch.Generator().manual_seed(0),
        **LIN,
    )

    dim_out = min(len(src_idx), len(tgt_idx))
    assert isinstance(src_idx, torch.Tensor)
    assert len(src_idx) == dim_out
    assert isinstance(tgt_idx, torch.Tensor)
    assert len(tgt_idx) == dim_out


# ===============================================================
# Tests for ot_quadratic_coupling
# ===============================================================
@pytest.fixture
def quadratic_inputs():
    torch.manual_seed(0)
    src_xx = torch.rand(4, 3)
    tgt_yy = torch.rand(5, 3)
    src_xy = torch.rand(4, 3)
    tgt_xy = torch.rand(5, 3)
    return src_xx, tgt_yy, src_xy, tgt_xy


@pytest.mark.parametrize("method", ["entropic_gromov_wasserstein", "entropic_fused_gromov_wasserstein"])
def test_ot_quadratic_coupling_basic(quadratic_inputs, method):
    src_xx, tgt_yy, src_xy, tgt_xy = quadratic_inputs
    src_idx, tgt_idx = ot_quadratic_coupling(
        source_quad=src_xx,
        target_quad=tgt_yy,
        source_lin=src_xy,
        target_lin=tgt_xy,
        method=method,
        generator=torch.Generator().manual_seed(0),
        **QUAD,
    )

    dim_out = min(len(src_xx), len(tgt_yy))
    assert isinstance(src_idx, torch.Tensor)
    assert isinstance(tgt_idx, torch.Tensor)
    assert isinstance(src_idx, torch.Tensor)
    assert len(src_idx) == dim_out
    assert isinstance(tgt_idx, torch.Tensor)
    assert len(tgt_idx) == dim_out
    assert (src_idx >= 0).all() and (tgt_idx >= 0).all()


def test_ot_quadratic_coupling_without_xy_couplings(quadratic_inputs):
    src_xx, tgt_yy, *_ = quadratic_inputs
    src_idx, tgt_idx = ot_quadratic_coupling(
        source_quad=src_xx,
        target_quad=tgt_yy,
        method="entropic_gromov_wasserstein",
        generator=torch.Generator().manual_seed(0),
        **QUAD,
    )

    dim_out = min(len(src_xx), len(tgt_yy))
    assert isinstance(src_idx, torch.Tensor)
    assert len(src_idx) == dim_out
    assert isinstance(tgt_idx, torch.Tensor)
    assert len(tgt_idx) == dim_out


def test_ot_quadratic_coupling_invalid_method_raises(quadratic_inputs):
    src_xx, tgt_yy, *_ = quadratic_inputs
    with pytest.raises(ValueError):
        ot_quadratic_coupling(
            source_quad=src_xx,
            target_quad=tgt_yy,
            method="invalid_method",
            generator=torch.Generator().manual_seed(0),
            **QUAD,
        )


# ===============================================================
# Tests for the coupling configs
# ===============================================================
@pytest.mark.parametrize(
    "spec",
    [
        {"type": "sckitflow.coupling.independent"},
        {"type": "sckitflow.coupling.pot.exact", "num_iter_max": 50},
        {"type": "sckitflow.coupling.pot.sinkhorn", "reg": 0.1},
        {"type": "sckitflow.coupling.pot.partial", "m": 0.5, "num_iter_max": 50},
        {"type": "sckitflow.coupling.pot.unbalanced", "reg_m": 2.0},
        {"type": "sckitflow.coupling.pot.gromov_wasserstein", "max_iter": 5},
        {"type": "sckitflow.coupling.pot.fused_gromov_wasserstein", "alpha": 0.3, "max_iter": 5},
    ],
)
def test_coupling_config_builds_a_match_fn(spec, small_tensors):
    source, target = small_tensors
    match_fn = CouplingConfig.from_spec(spec).build()
    src_idx, tgt_idx = match_fn(
        source_lin=source,
        target_lin=target,
        source_quad=source,
        target_quad=target,
        generator=torch.Generator().manual_seed(0),
    )
    assert len(src_idx) == len(tgt_idx) == len(source)


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "sckitflow.coupling.pot.sinkhorn", "regg": 0.1},
        {"type": "sckitflow.coupling.pot.exact", "reg": 0.1},
        {"type": "sckitflow.coupling.pot.sinkhorn", "m": 0.5},
        {"type": "sckitflow.coupling.pot.gromov_wasserstein", "alpha": 0.3},
    ],
)
def test_coupling_config_rejects_settings_its_solver_ignores(spec):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CouplingConfig.from_spec(spec)


def test_independent_coupling_uses_quad_reps_and_the_smaller_side():
    src_idx, tgt_idx = independent_coupling(
        source_lin=None,
        target_lin=None,
        source_quad=torch.rand(6, 2),
        target_quad=torch.rand(4, 2),
        generator=torch.Generator().manual_seed(0),
    )
    assert len(src_idx) == len(tgt_idx) == 4
    assert len(src_idx.unique()) == 4 and src_idx.max() < 6 and tgt_idx.max() < 4


def test_ot_linear_coupling_requires_linear_reps():
    with pytest.raises(ValueError, match="requires linear source and target"):
        ot_linear_coupling(
            source_lin=None,
            target_lin=None,
            source_quad=torch.rand(4, 2),
            target_quad=torch.rand(4, 2),
            method="sinkhorn",
            scale_cost="mean",
            generator=torch.Generator().manual_seed(0),
            **LIN,
        )


def _float32_reps():
    rng = np.random.default_rng(0)
    return rng.normal(size=(40, 4)).astype("float32"), rng.normal(size=(40, 6)).astype("float32")


def test_gromov_wasserstein_defaults_find_a_plan_on_float32():
    source, target = _float32_reps()
    match = GromovWassersteinCouplingConfig().build()
    *_, plan = match(
        source_quad=source, target_quad=target, generator=torch.Generator().manual_seed(0), return_matrix=True
    )
    assert torch.isfinite(plan).all() and abs(plan.sum().item() - 1) < 1e-3


@pytest.mark.parametrize(
    "plan", [torch.zeros(2, 3), torch.full((2, 3), float("nan")), torch.tensor([[1.0, 0, 0], [0, float("inf"), 0]])]
)
def test_a_degenerate_plan_falls_back_to_uniform(plan):
    torch.testing.assert_close(_sanitize_coupling_matrix(plan), torch.full((2, 3), 1 / 6))


@pytest.mark.parametrize(
    "plan",
    [
        [[0.45, 0.05], [0.05, 0.45]],
        [[0.20, 0.10, 0.03], [0.02, 0.25, 0.05], [0.10, 0.05, 0.20]],
        [[0.30, 0.03], [0.05, 0.22], [0.15, 0.25]],
    ],
)
def test_sampled_pairs_follow_the_plan(plan):
    plan = torch.tensor(plan, dtype=torch.float64)
    src, tgt = _select_indices(plan, 40000, generator=torch.Generator().manual_seed(0))
    counts = torch.zeros_like(plan).index_put_((src, tgt), torch.ones_like(src, dtype=plan.dtype), accumulate=True)
    torch.testing.assert_close(counts / counts.sum(), plan, atol=0.008, rtol=0)


@pytest.mark.slow
def test_large_plan_sampling_preserves_pair_probabilities():
    plan = _large_sinkhorn_plan(reg=0.05)
    row_cdf = _row_cdf(plan).double()
    rows = row_cdf.diff(prepend=row_cdf.new_zeros(1)) / row_cdf[-1]
    total = plan.sum(dtype=torch.float64)
    # Difference the actual float32 CDFs in double precision, a few rows at a time to bound memory.
    l1 = 0.0
    for src in torch.arange(len(plan)).split(256):
        cdf = _column_cdf(plan, src).double()
        conditional = cdf.diff(dim=1, prepend=cdf.new_zeros(len(src), 1)) / cdf[:, -1:]
        l1 += (rows[src, None] * conditional - plan[src].double() / total).abs().sum()
    assert l1 / 2 < 1e-3


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
    ],
)
def test_low_precision_sampling_matches_float32(dtype, device):
    plan = torch.rand(64, 64, generator=torch.Generator().manual_seed(0)).to(device=device, dtype=dtype)

    def sample(p):
        return _select_indices(p, 4096, generator=torch.Generator(device=device).manual_seed(1))

    torch.testing.assert_close(sample(plan), sample(plan.float()))


def test_sampled_pair_counts_fit_nonuniform_plan():
    gen = torch.Generator().manual_seed(0)
    plan = torch.rand(64, 64, generator=gen) + 0.5
    src, tgt = _select_indices(plan, 131072, generator=gen)
    counts = torch.bincount(src * 64 + tgt, minlength=plan.numel())
    expected = plan.flatten().double()
    expected *= len(src) / expected.sum()
    assert chisquare(counts.numpy(), expected.numpy()).pvalue > 1e-4


def test_sampling_takes_plans_past_multinomials_limit():
    plan = torch.zeros(4097, 4097)  # 2**24 + 8193 entries
    plan[4096, 4095] = 1.0
    src, tgt = _select_indices(plan, 5, generator=torch.Generator().manual_seed(0))
    assert src.tolist() == [4096] * 5 and tgt.tolist() == [4095] * 5


def _match_on(device):
    gen = torch.Generator(device=device).manual_seed(0)
    source, target = torch.rand(8, 3, generator=gen, device=device), torch.rand(9, 3, generator=gen, device=device)
    lin = ot_linear_coupling(
        source_lin=source,
        target_lin=target,
        method="sinkhorn",
        scale_cost="mean",
        return_matrix=True,
        generator=torch.Generator(device=device).manual_seed(1),
        **LIN,
    )
    quad = ot_quadratic_coupling(
        source_quad=source,
        target_quad=target,
        method="entropic_gromov_wasserstein",
        return_matrix=True,
        generator=torch.Generator(device=device).manual_seed(1),
        **{**QUAD, "scale_cost": "mean"},
    )
    return lin, quad


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
    ],
)
def test_ot_couplings_stay_in_torch_on_the_inputs_device(device):
    first, second = _match_on(device), _match_on(device)
    for out in first:
        assert all(isinstance(t, torch.Tensor) and t.device.type == device for t in out)
        assert not out[0].is_floating_point() and not out[1].is_floating_point()
    # a seeded generator gives the same pairs
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_plan_sampling_does_not_sync_with_the_host():
    cost = torch.rand(64, 48, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(0)
    torch.cuda.set_sync_debug_mode("error")
    try:
        for scale in ("mean", "max", "median", 2.0):
            _scale_distance_matrix(cost, scale_method=scale)
        plan = _sanitize_coupling_matrix(torch.softmax(-cost.flatten(), 0).view_as(cost))
        src, tgt = _select_indices(plan, 64, generator=generator)
        cost[src, tgt]  # the indices index the batch on device
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert src.is_cuda and tgt.is_cuda


@pytest.mark.parametrize("config", [GromovWassersteinCouplingConfig, FusedGromovWassersteinCouplingConfig])
def test_quadratic_inner_sinkhorn_settings_reach_pot(config, monkeypatch, small_tensors):
    seen = {}

    def sinkhorn(a, b, M, reg, **kwargs):
        seen.update(kwargs)
        return a[:, None] * b[None, :]

    monkeypatch.setattr(pot, "sinkhorn", sinkhorn)
    source, target = small_tensors
    match = config(inner_num_iter_max=7, inner_stop_thr=1e-4).build()
    match(source_lin=source, target_lin=target, source_quad=source, target_quad=target, generator=torch.Generator())
    assert seen["numItermax"] == 7 and seen["stopThr"] == 1e-4 and seen["method"] == "sinkhorn_log"
    seen.clear()
    config().build()(
        source_lin=source, target_lin=target, source_quad=source, target_quad=target, generator=torch.Generator()
    )
    assert "numItermax" not in seen and "stopThr" not in seen
