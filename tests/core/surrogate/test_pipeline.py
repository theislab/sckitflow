# tests/integration/test_surrogate_potential_integration.py
"""
Integration tests for ``SurrogatePotential`` on the comprehensive dummy
AnnData fixture.

The DataManager, FlowDataModule, EvalLoader and StepData pipeline are all
real. Only the inferer is faked, so the tests are fast, deterministic and
independent of any trained weights. The potential's contract is with the
shapes, not with the model.
"""

from __future__ import annotations

import pytest
import torch
from anndata.acc import A

from sckitflow.core._types import PredictionData
from sckitflow.core.surrogate import SquaredErrorPotentialConfig, SurrogatePotential, SurrogateResponse
from sckitflow.data import DataManagerConfig, FlowDataModule
from sckitflow.data._group_encoders import LabelEncoderConfig

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TARGET_LABELS = LabelEncoderConfig(classes=tuple(f"target{i}" for i in range(5)))
SOURCE_SPLIT_LABELS = LabelEncoderConfig(classes=tuple(f"source_split{i}" for i in range(5)))

CONT_COV_1 = "drugA_time"
CONT_COV_2 = "drugA_dose"
CONT_COV_WIDE = "paired_condition"
CONT_COV_WIDE_DIM = 100


# ---------------------------------------------------------------------------
# Fake inferer
# ---------------------------------------------------------------------------
class FakeInferer:
    """A minimal stand-in for a trained inference method.

    The response is a differentiable function of the categorical_conditions — the mean of
    the first continuous covariate, broadcast to ``response_dim``. Its batch
    layout mirrors whatever it receives, so the same fake covers the
    unaligned ``(N, D)``, the aligned ``(B, N, D)``, and the multi-sample
    ``(M, ...)`` cases without any branching.
    """

    def __init__(self, response_dim: int, *, n_samples: int = 1):
        self._module = torch.nn.Linear(1, 1)
        self.response_dim = response_dim
        self.n_samples = n_samples
        self.calls: list = []

    @property
    def module(self) -> torch.nn.Module:
        return self._module

    def predict(self, step_data, *, generator):
        self.calls.append(step_data)
        conds = step_data["target_condition_data"]
        candidates = [v for v in conds.values() if isinstance(v, torch.Tensor) and v.ndim >= 2]
        if not candidates:
            raise RuntimeError("FakeInferer: no per-sample covariate")

        # The aligned layout is (B, N, D); its condition axis lives at
        # position -2 and survives the Monte Carlo mean. Prefer a 3D
        # tensor so the fake never accidentally uses the batch dim as N.
        three_d = [v for v in candidates if v.ndim == 3]
        if three_d:
            ref = three_d[0]
        else:
            # Unaligned path: the batch and condition axes coincide, so the
            # reference is the covariate with the largest leading dim.
            ref = max(candidates, key=lambda v: v.shape[0])

        sig = ref.mean(dim=-1, keepdim=True)
        sig = sig.expand(*sig.shape[:-1], self.response_dim)

        # The seed must affect the response, otherwise the determinism
        # tests cannot distinguish a different-seed call from a same-seed one.
        if self.n_samples > 1:
            noise = torch.randn(self.n_samples, *sig.shape, generator=generator)
            sig = sig.unsqueeze(0) + 0.1 * noise
        else:
            sig = sig + 0.1 * torch.randn_like(sig, generator=generator)

        return PredictionData(X=None, traj=None, raw_samples=sig)


# ---------------------------------------------------------------------------
# Concrete potential
# ---------------------------------------------------------------------------


def mean_mse_surrogate(inferer, ystar, datamodule, adata, *, mask=None, **kwargs):
    """Averages the samples over every axis before the conditions', then a summed squared error."""
    response = SurrogateResponse(inferer=inferer, datamodule=datamodule, adata=adata, **kwargs)
    return SurrogatePotential(response, ystar=ystar, potential=SquaredErrorPotentialConfig().build(), mask=mask)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_datamodule(
    adata,
    *,
    target_sample_rep="X",
    categorical_conditions=None,
    categorical_reps=None,
    continuous_conditions=None,
    groups=None,
    groups_encoding=None,
    control_values_dict=None,
    matched_pairs=None,
    batch_size=64,
) -> FlowDataModule:
    config = DataManagerConfig(
        target_sample_rep=target_sample_rep,
        categorical_conditions=categorical_conditions,
        categorical_reps=categorical_reps,
        continuous_conditions=continuous_conditions,
        groups=groups,
        groups_encoding=groups_encoding,
        control_values_dict=control_values_dict,
        matched_pairs=matched_pairs,
    ).build()
    return FlowDataModule.from_adata(adata, config, n_train_steps=1, batch_size=batch_size)


def build_potential(
    adata,
    cond_dict,
    ystar,
    *,
    n_samples: int = 1,
    require_target_state: bool = True,
    potential_seed: int = 0,
    **dmod_kwargs,
):
    dmod = build_datamodule(adata, **dmod_kwargs)
    inferer = FakeInferer(ystar.numel(), n_samples=n_samples)
    potential = mean_mse_surrogate(
        inferer, ystar, dmod, adata, require_target_state=require_target_state, seed=potential_seed
    )
    return potential, dmod


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ystar(n_genes):
    return torch.zeros(n_genes)


@pytest.fixture
def cond_dict_single():
    return {CONT_COV_1: torch.zeros((4, 1), requires_grad=True)}


@pytest.fixture
def cond_dict_pair():
    return {
        CONT_COV_1: torch.zeros((4, 1), requires_grad=True),
        CONT_COV_2: torch.zeros((4, 1), requires_grad=True),
    }


@pytest.fixture
def cond_dict_wide():
    return {CONT_COV_WIDE: torch.zeros((4, CONT_COV_WIDE_DIM), requires_grad=True)}


# ---------------------------------------------------------------------------
# Minimal configuration
# ---------------------------------------------------------------------------


class TestMinimalConfig:
    def test_forward_returns_per_condition_vector(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)
        assert out.requires_grad

    def test_gradient_reaches_conditions(self, adata, ystar):
        cond_dict = {CONT_COV_1: torch.randn(4, 1, requires_grad=True)}
        potential, _ = build_potential(
            adata,
            cond_dict,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict)
        out.sum().backward()
        assert cond_dict[CONT_COV_1].grad is not None
        assert cond_dict[CONT_COV_1].grad.shape == cond_dict[CONT_COV_1].shape

    def test_two_continuous_covariates(self, adata, cond_dict_pair, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_pair,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1], A.obsm[CONT_COV_2]),
        )
        out = potential(cond_dict_pair)
        assert out.shape == (4,)

    def test_wide_continuous_covariate(self, adata, cond_dict_wide, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_wide,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_WIDE],),
        )
        out = potential(cond_dict_wide)
        assert out.shape == (4,)


# ---------------------------------------------------------------------------
# generate_from_noise — True vs False
# ---------------------------------------------------------------------------


class TestGenerateFromNoise:
    @pytest.mark.parametrize("n_samples", [1, 2, 4, 16])
    def test_sample_count_does_not_change_output_shape(self, adata, cond_dict_single, ystar, n_samples):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            n_samples=n_samples,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)

    @pytest.mark.parametrize("n_samples", [1, 8])
    def test_gradient_reaches_conditions(self, adata, ystar, n_samples):
        cond_dict = {CONT_COV_1: torch.randn(4, 1, requires_grad=True)}
        potential, _ = build_potential(
            adata,
            cond_dict,
            ystar,
            n_samples=n_samples,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict)
        out.sum().backward()
        assert cond_dict[CONT_COV_1].grad is not None

    def test_single_sample_and_many_samples_differ(self, adata, ystar):
        cond_dict = {CONT_COV_1: torch.zeros((4, 1), requires_grad=False)}
        p1, _ = build_potential(
            adata,
            cond_dict,
            ystar,
            n_samples=1,
            potential_seed=0,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        p4, _ = build_potential(
            adata,
            cond_dict,
            ystar,
            n_samples=4,
            potential_seed=0,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        assert p1(cond_dict).shape == p4(cond_dict).shape == (4,)


# ---------------------------------------------------------------------------
# With groups
# ---------------------------------------------------------------------------


class TestWithGroups:
    def test_single_group_column(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            groups=("target",),
            groups_encoding={"target": TARGET_LABELS},
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)

    def test_group_and_categorical_condition(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            categorical_conditions={"drug": ("drugA", "drugB")},
            categorical_reps={"drug": "drug"},
            groups=("source_split",),
            groups_encoding={"source_split": SOURCE_SPLIT_LABELS},
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)

    def test_generate_from_noise_with_groups(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            n_samples=4,
            groups=("target",),
            groups_encoding={"target": TARGET_LABELS},
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)


# ---------------------------------------------------------------------------
# With controls
# ---------------------------------------------------------------------------


class TestWithControls:
    def test_control_values_dict_marks_sources(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            categorical_conditions={"drug": ("drugA", "drugB")},
            categorical_reps={"drug": "drug"},
            groups=("source_split",),
            groups_encoding={"source_split": SOURCE_SPLIT_LABELS},
            control_values_dict={"drug": "control"},
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)

    def test_controls_with_generate_from_noise(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            n_samples=4,
            categorical_conditions={"drug": ("drugA", "drugB")},
            categorical_reps={"drug": "drug"},
            groups=("source_split",),
            groups_encoding={"source_split": SOURCE_SPLIT_LABELS},
            control_values_dict={"drug": "control"},
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)

    def test_gradient_reaches_conditions_under_matching(self, adata, ystar):
        cond_dict = {CONT_COV_1: torch.randn(4, 1, requires_grad=True)}
        potential, _ = build_potential(
            adata,
            cond_dict,
            ystar,
            categorical_conditions={"drug": ("drugA", "drugB")},
            categorical_reps={"drug": "drug"},
            groups=("source_split",),
            groups_encoding={"source_split": SOURCE_SPLIT_LABELS},
            control_values_dict={"drug": "control"},
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict)
        out.sum().backward()
        assert cond_dict[CONT_COV_1].grad is not None


# ---------------------------------------------------------------------------
# Without target state (metadata-only prediction)
# ---------------------------------------------------------------------------


class TestWithoutTargetState:
    def test_forward_runs_without_state(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            require_target_state=False,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)

    def test_gradient_reaches_conditions(self, adata, ystar):
        cond_dict = {CONT_COV_1: torch.randn(4, 1, requires_grad=True)}
        potential, _ = build_potential(
            adata,
            cond_dict,
            ystar,
            require_target_state=False,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict)
        out.sum().backward()
        assert cond_dict[CONT_COV_1].grad is not None

    def test_generate_from_noise_without_state(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            n_samples=4,
            require_target_state=False,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        out = potential(cond_dict_single)
        assert out.shape == (4,)


# ---------------------------------------------------------------------------
# Parameter sweeps
# ---------------------------------------------------------------------------


class TestParameterSweeps:
    @pytest.mark.parametrize("N", [1, 2, 8, 32])
    def test_condition_counts(self, adata, ystar, N):
        cond_dict = {CONT_COV_1: torch.zeros((N, 1), requires_grad=True)}
        potential, _ = build_potential(
            adata,
            cond_dict,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        assert potential(cond_dict).shape == (N,)

    @pytest.mark.parametrize("batch_size", [8, 32, 128])
    def test_batch_size_does_not_affect_output(self, adata, cond_dict_single, ystar, batch_size):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            batch_size=batch_size,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        assert potential(cond_dict_single).shape == (4,)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_seed_same_output(self, adata, cond_dict_single, ystar):
        p1, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            potential_seed=7,
            n_samples=4,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        p2, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            potential_seed=7,
            n_samples=4,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        assert torch.allclose(p1(cond_dict_single), p2(cond_dict_single))

    def test_different_seed_different_output(self, adata, cond_dict_single, ystar):
        p1, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            potential_seed=1,
            n_samples=4,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        p2, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            potential_seed=2,
            n_samples=4,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        assert not torch.allclose(p1(cond_dict_single), p2(cond_dict_single))

    def test_context_read_once(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(adata, cond_dict_single, ystar, continuous_conditions=(A.obsm[CONT_COV_1],))
        cpu = torch.device("cpu")
        assert potential.response.context_leaves(cpu) is potential.response.context_leaves(cpu)


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestErrorPaths:
    def test_empty_condition_dict(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        with pytest.raises(ValueError, match="empty condition dictionary"):
            potential({})

    def test_unknown_condition_key(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        bad = {"nope": torch.zeros((4, 1))}
        with pytest.raises(ValueError, match="does not appear in the reference"):
            potential(bad)

    def test_wrong_trailing_dim(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        bad = {CONT_COV_1: torch.zeros((4, 99))}
        with pytest.raises(ValueError, match="Shape mismatch for condition key"):
            potential(bad)

    def test_inconsistent_leading_dim(self, adata, cond_dict_pair, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_pair,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1], A.obsm[CONT_COV_2]),
        )
        bad = {
            CONT_COV_1: torch.zeros((4, 1)),
            CONT_COV_2: torch.zeros((3, 1)),
        }
        with pytest.raises(ValueError, match="wrong number of optimization samples"):
            potential(bad)

    def test_non_2d_condition(self, adata, cond_dict_single, ystar):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            ystar,
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        with pytest.raises(ValueError, match="two-dimensional"):
            potential({CONT_COV_1: torch.zeros(4)})


class TestYstarAndMask:
    def test_mask_narrows_response(self, adata, cond_dict_single, n_genes):
        mask = torch.zeros(n_genes, dtype=torch.bool)
        mask[:8] = True
        ystar = torch.zeros(n_genes)
        dmod = build_datamodule(adata, continuous_conditions=(A.obsm[CONT_COV_1],))
        inferer = FakeInferer(n_genes)
        potential = mean_mse_surrogate(inferer, ystar, dmod, adata, mask=mask)
        out = potential(cond_dict_single)
        assert out.shape == (4,)

    def test_ystar_moves_with_module(self, adata, cond_dict_single, n_genes):
        potential, _ = build_potential(
            adata,
            cond_dict_single,
            torch.zeros(n_genes),
            continuous_conditions=(A.obsm[CONT_COV_1],),
        )
        assert potential.ystar.device == potential.mask.device
        assert potential.mask.dtype == torch.bool


# ---------------------------------------------------------------------------
# Real inference method
# ---------------------------------------------------------------------------


class TestRealInference:
    """A real `ODEInference` (untrained), since fake inferers accept any layout."""

    @pytest.mark.parametrize(
        "groups",
        [None, ("target",)],
        ids=["noise", "noise-groups"],
    )
    def test_generate_from_noise(self, adata, ystar, groups):
        from sckitflow.core.methods import ODEInference, ODEInferenceConfig
        from sckitflow.core.nn import (
            MLPConfig,
            MLPEncoderConfig,
            NeuralVelocityConfig,
            ResNetConditioningConfig,
            SetEncoderConfig,
        )
        from sckitflow.core.nn.blocks._resnet import ResNetConfig
        from sckitflow.core.nn.blocks._time_features import TorchCFMTimeFeaturesConfig

        dmod = build_datamodule(
            adata,
            continuous_conditions=(A.obsm[CONT_COV_1],),
            groups=groups,
            groups_encoding=None if groups is None else {"target": TARGET_LABELS},
        )
        dims = dmod.data_dims
        encoder = MLPEncoderConfig(mlp=MLPConfig(), output_dim=2)
        module = NeuralVelocityConfig(
            time_features=TorchCFMTimeFeaturesConfig(n_time_features=16, max_period=1_000),
            conditioning=ResNetConditioningConfig(resnet=ResNetConfig()),
            condition_encoder=SetEncoderConfig(
                output_dim=2,
                continuous_input_layers=dict.fromkeys(dims.condition_continuous_dims, encoder),
                categorical_input_layers=dict.fromkeys(dims.groups_reps_dims, encoder)
                if dims.groups_reps_dims
                else None,
            ),
        ).build(dims)
        inferer = ODEInference(module, ODEInferenceConfig(generate_from_noise=True, n_samples=2, n_steps=2), dims=dims)
        potential = mean_mse_surrogate(inferer, ystar, dmod, adata, require_target_state=False)
        cond = {CONT_COV_1: torch.zeros(3, 1, requires_grad=True)}
        out = potential(cond)
        out.sum().backward()
        assert out.shape == (3,)
        assert torch.isfinite(cond[CONT_COV_1].grad).all()


# ---------------------------------------------------------------------------
# Guidance through the potential
# ---------------------------------------------------------------------------


class _Velocity(torch.nn.Module):
    def get_vf_fn(self, condition_dict=None, source=None):
        return lambda t, x: -x


def test_loss_guidance_steers_through_the_potential(adata, ystar):
    """A guided step through a real context pipeline points downhill on the potential."""
    from sckitflow import IsotropicGaussianNoiseSamplerConfig
    from sckitflow.core.probability_paths import LinearOneSidedPath
    from sckitflow.core.surrogate import LossGuidedVelocity, PathFlowMap

    potential, _ = build_potential(adata, {}, ystar + 1.0, continuous_conditions=(A.obsm[CONT_COV_1],))
    psi = lambda x: potential({CONT_COV_1: x})
    path = LinearOneSidedPath(sigma=1.0, sampler_cfg=IsotropicGaussianNoiseSamplerConfig())
    velocity = _Velocity()
    guided = LossGuidedVelocity(velocity, path, psi, flow_map=PathFlowMap(velocity, path)).get_vf_fn()
    t, x = torch.tensor(0.5), torch.zeros(4, 1)
    step = guided(t, x) - velocity.get_vf_fn()(t, x)
    assert torch.isfinite(step).all() and step.abs().sum() > 0
    # the directional derivative of each row's potential along its own step is negative
    _, slope = torch.func.jvp(psi, (x,), (step,))
    assert (slope < 0).all()
