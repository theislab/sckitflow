"""Leaf weighting: which group a training batch is drawn from."""

from unittest.mock import patch

import numpy as np
import pytest
from tests.data.shared import with_split

import sckitflow.data._loader as loader_module
from sckitflow.data import DataManagerConfig
from sckitflow.data._weighting import (
    GroupShareWeightingConfig,
    GroupUniformWeightingConfig,
    LeafWeightingConfig,
    UniformWeightingConfig,
)
from sckitflow.data.sim import get_dummy_adata

COLS = ("dataset", "drug")
LEAVES = [("a", "d1"), ("a", "d2"), ("a", "d3"), ("b", "d1")]


def test_uniform():
    assert UniformWeightingConfig().weights(LEAVES, COLS) == dict.fromkeys(LEAVES, 1.0)


def test_group_uniform_gives_every_dataset_the_same_total():
    w = GroupUniformWeightingConfig(by=("dataset",)).weights(LEAVES, COLS)
    assert sum(v for k, v in w.items() if k[0] == "a") == pytest.approx(0.5)
    assert w[("b", "d1")] == pytest.approx(0.5)


def test_group_share_replays_a_fixed_share():
    w = GroupShareWeightingConfig(by=("dataset",), shares={"b": 0.7}, rest=0.3).weights(LEAVES, COLS)
    assert w[("b", "d1")] == pytest.approx(0.7)
    assert [w[leaf] for leaf in LEAVES[:3]] == pytest.approx([0.1] * 3)


def test_group_share_without_rest_leaves_the_others_out():
    w = GroupShareWeightingConfig(by=("dataset", "drug"), shares={"a|d2": 1.0}).weights(LEAVES, COLS)
    assert w == {("a", "d1"): 0.0, ("a", "d2"): 1.0, ("a", "d3"): 0.0, ("b", "d1"): 0.0}


def test_by_must_be_group_columns():
    with pytest.raises(ValueError, match="tissue"):
        GroupUniformWeightingConfig(by=("tissue",)).weights(LEAVES, COLS)


def test_shares_are_non_negative():
    with pytest.raises(ValueError):
        GroupShareWeightingConfig(by=("dataset",), shares={"a": -1.0})


def test_spec_round_trip():
    spec = {"type": "leaf_weighting.group_share", "by": ["dataset"], "shares": {"a": 0.5}, "rest": 0.5}
    config = LeafWeightingConfig.from_spec(spec)
    assert isinstance(config, GroupShareWeightingConfig)
    assert LeafWeightingConfig.from_spec(config.to_spec()) == config


def test_training_loader_draws_groups_by_the_configured_weights():
    adata = get_dummy_adata(
        n_obs_pert=400,
        n_obs_ctrl=100,
        n_genes=6,
        obs_columns_to_nunique_and_prefix={"drug": (3, "drug"), "cell_line": (2, "cell_line")},
        uns_keys_to_nunique_prefix_and_dim={"drug": (3, "drug", 4), "cell_line": (2, "cell_line", 3)},
        obs_columns_to_fixed_val={"drug": "control"},
        rng=np.random.default_rng(0),
    )
    adata = with_split(adata, cols=("cell_line", "drug"), labels=("train",), control_col="drug")
    lines = sorted(set(adata.obs["cell_line"]))
    dm = DataManagerConfig(
        target_sample_rep="X",
        categorical_conditions={"drug": ["drug"]},
        categorical_reps={"drug": "drug"},
        control_values_dict={"drug": "control"},
        groups=("cell_line",),
        groups_reps={"cell_line": "cell_line"},
        split_by="split",
        leaf_weighting={
            "type": "leaf_weighting.group_share",
            "by": ["cell_line"],
            "shares": {lines[0]: 0.8},
            "rest": 0.2,
        },
    ).build()
    with patch.object(loader_module, "Stream", wraps=loader_module.Stream) as stream:
        dm.get_dataloaders(adata, batch_size=8)
    primary = next(c.kwargs["weights"] for c in stream.call_args_list if c.args[0] == loader_module._PRIMARY)
    by_line = {line: sum(w for leaf, w in primary.items() if leaf[1] == line) for line in lines}
    assert by_line[lines[0]] == pytest.approx(0.8)
    assert by_line[lines[1]] == pytest.approx(0.2)
