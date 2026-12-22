"""Role-specific grouping, splitting and chunked reads."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from anndata.acc import A

from sckitflow.data import DataManagerConfig, GroupConditionConfig, SourceConditionConfig
from sckitflow.data._group_encoders import OneHotEncoderConfig


def cells(**columns) -> AnnData:
    """One feature per cell holding its row number, so a streamed row names itself."""
    obs = pd.DataFrame(columns)
    obs.index = obs.index.astype(str)
    return AnnData(np.arange(len(obs), dtype=np.float32)[:, None], obs=obs)


def manager(**sampling):
    return DataManagerConfig(target_sample_rep=A.X, **sampling).build()


@pytest.mark.parametrize("shared", ["source", "target", "neither", "both"])
def test_split_membership_on_both_sides(shared):
    labels = ["train", "test"] * 8
    common = ["all"] * len(labels)
    adata = cells(
        is_source=[True] * 16 + [False] * 16,
        split=(common if shared in ("source", "both") else labels)
        + (common if shared in ("target", "both") else labels),
    )
    dm = manager(source="is_source", split_by="split")
    loaders = dm.get_dataloaders(adata, batch_size=4, return_index=True)
    assert set(loaders) == ({"train"} if shared == "both" else {"train", "test"})
    for name, loader in loaders.items():
        eligible = adata.obs.split.isin([name, "all"])
        assert len(loader) == sum(eligible & ~adata.obs.is_source) // 4
        for batch in loader:
            for role in ["source", "target"]:
                ids = batch[f"{role}_row"].numpy()
                assert eligible.iloc[ids].all()
                assert (adata.obs.is_source.iloc[ids] == (role == "source")).all()
                np.testing.assert_array_equal(batch[f"{role}_state"][:, 0], ids)
        [(batch, key)] = dm.get_eval_loader(adata, split=name)
        assert key == ()
        expected = np.flatnonzero(eligible & ~adata.obs.is_source)
        np.testing.assert_array_equal(batch["target_state"][:, 0], expected)
        assert batch["n_obs"] == len(expected)
        assert eligible.iloc[batch["source_state"][:, 0].numpy().astype(int)].all()


def test_a_split_only_sources_carry_builds_no_loader():
    adata = cells(src=[True] * 8 + [False] * 8, split=["train", "test"] * 4 + ["train"] * 8)
    assert set(manager(source="src", split_by="split").get_dataloaders(adata, batch_size=4)) == {"train"}


def test_eval_checks_only_the_requested_split():
    adata = cells(drug=["a", "a", "b"], split=["all", "train", "test"])
    dm = manager(target_group_by=["drug"], split_by="split")
    assert {key for _, key in dm.get_eval_loader(adata, split="test")} == {("a",), ("b",)}
    with pytest.raises(ValueError, match="Multiple eligible partitions for target"):
        dm.get_eval_loader(adata, split="train")


@pytest.mark.parametrize("memory", [False, True])
def test_role_specific_files_and_chunks(memory):
    donor = ["a"] * 16 + ["b"] * 16
    src = cells(panel="RNA", donor=donor, run=([1] * 8 + [2] * 8) * 2)
    tgt = cells(panel="ATAC", donor=donor, plate=(["p"] * 8 + ["q"] * 8) * 2)
    config = DataManagerConfig(
        target_sample_rep=A.X,
        source={"panel": "RNA"},
        source_group_by=["run"],
        target_group_by=["plate"],
        match_on=["donor"],
    )
    dm = DataManagerConfig.from_spec(config.to_spec()).build()
    assert dm.source_group_cols == ("donor", "run")
    assert dm.target_group_cols == ("donor", "plate")
    assert dm.source_partition_cols == ("panel", "donor", "run")
    assert dm.target_partition_cols == ("panel", "donor", "plate")
    assert [*dm.get_eval_loader([src, tgt])][0][1] == ("a", "p")
    train = dm.get_dataloaders(
        [src, tgt],
        batch_size=8,
        chunk_size=4,
        source_chunk_size=1 if memory else 2,
        source_in_memory=memory,
        return_index=True,
        n_iters=16,
    )["train"]
    for batch in train:
        a = src.obs.iloc[batch["source_row"].numpy()]
        b = tgt.obs.iloc[batch["target_row"].numpy()]
        assert a.run.nunique() == b.plate.nunique() == 1
        assert set(a.donor) == set(b.donor)
        assert (batch["source_dataset"] == 0).all() and (batch["target_dataset"] == 1).all()


def test_a_split_reads_only_its_own_files():
    parts = [cells(src=[src] * 8, split=[label] * 8) for label in ("train", "test") for src in (True, False)]
    batch = next(
        iter(manager(source="src", split_by="split").get_dataloaders(parts, batch_size=4, return_index=True)["test"])
    )
    assert (batch["source_dataset"] == 2).all() and (batch["target_dataset"] == 3).all()
    parts[3].obsm["resp"] = np.ones((8, 1), dtype=np.float32)  # the train targets in parts[1] lack it
    dm = manager(source="src", split_by="split", target_continuous_covs=(A.obsm["resp"],))
    [(batch, _)] = dm.get_eval_loader(parts, split="test", require_target_state=False, max_per_group=3)
    assert batch["n_obs"] == 3


def test_repeated_runs_preserve_backed_row_indices(tmp_path):
    import zarr

    labels = ["train", "test", "train", "test"]
    adata = cells(src=np.repeat([True, False], 16), split=np.repeat(labels * 2, 4))
    disk = zarr.open_array(tmp_path / "data.zarr", mode="w", shape=adata.shape, chunks=(4, 1), dtype="float32")
    disk[:] = adata.X
    adata.X = disk
    loaders = manager(source="src", split_by="split").get_dataloaders(
        adata, source_in_memory=False, batch_size=4, chunk_size=4, source_chunk_size=2, return_index=True, n_iters=16
    )
    for name, loader in loaders.items():
        seen = set()
        for batch in loader:
            for role in ["source", "target"]:
                ids = batch[f"{role}_row"].numpy()
                np.testing.assert_array_equal(batch[f"{role}_state"][:, 0], ids)
                assert set(adata.obs.split.iloc[ids]) == {name}
                seen.update(ids)
        assert seen == set(np.flatnonzero(adata.obs.split == name))


ONE_LABEL = r"differ in \['split'\]\. To fix, give all of the group's rows one label, 'all' or 'train'"


@pytest.mark.parametrize(
    ("obs", "source", "side", "fix"),
    [
        ({"src": [True, True, False, False], "split": ["all", "train", "train", "train"]}, "src", "source", ONE_LABEL),
        ({"src": [True, True, False, False], "split": ["train", "train", "all", "train"]}, "src", "target", ONE_LABEL),
        (
            {"panel": ["small", "medium", "large"]},
            {"panel": "small"},
            "target",
            r"differ in \['panel'\]\. To fix, add \['panel'\] to target_group_by",
        ),
    ],
    ids=["shared_source", "shared_target", "two_target_panels"],
)
def test_one_group_with_several_eligible_keys_is_refused(obs, source, side, fix):
    split = "train" if "split" in obs else None
    dm = manager(source=source, split_by=None if split is None else "split")
    match = rf"Multiple eligible partitions for {side} group .* {fix}.*what-sampling-can-express"
    with pytest.raises(ValueError, match=match):
        dm.get_dataloaders(cells(**obs))
    with pytest.raises(ValueError, match=match):
        dm.get_eval_loader(cells(**obs), split=split)


def test_a_boolean_selector_pools_target_panels():
    adata = cells(panel=["small", "medium", "large"], src=[True, False, False])
    [(batch, _)] = manager(source="src").get_eval_loader(adata)
    assert batch["n_obs"] == 2


@pytest.mark.parametrize(
    ("column", "selector", "target"),
    [
        ([0] * 4 + [1] * 4, 0, 1),
        ([0] * 4 + [1] * 4, "0", 1),
        ([0.0] * 4 + [1.0] * 4, "0", 1.0),
        (["1"] * 4 + ["2"] * 4, 1, "2"),
    ],
)
def test_a_selector_value_reads_as_the_column_dtype(column, selector, target):
    [(batch, key)] = manager(source={"dose": selector}, target_group_by=["dose"]).get_eval_loader(cells(dose=column))
    assert key == (target,)
    assert batch["n_obs"] == batch["source_state"].shape[0] == 4


@pytest.mark.parametrize(
    ("empty", "value", "empty_value"),
    [("vehicle", "treated", "vehicle"), (0, 1, 0), (0, 1, "0"), (0.0, 1.0, 0), (0.0, 1.0, "0")],
)
def test_an_empty_slot_leaves_the_set_on_targets_too(empty, value, empty_value):
    """The sources and some targets hold ``empty``; those targets encode as the empty set."""
    adata = cells(src=[True] * 4 + [False] * 8, dose=[empty] * 8 + [value] * 4)
    adata.uns["dose"] = {value: np.ones(2)}
    condition = GroupConditionConfig(columns=["dose"], encoding="dose", empty_value=empty_value)
    dm = manager(source="src", target_group_by=["dose"], conditions={"dose": condition})
    sizes = {key: batch["target_group_data"]["dose"].shape[1] for batch, key in dm.get_eval_loader(adata)}
    assert sizes == {(empty,): 0, (value,): 1}


def test_condition_widths_need_no_target_rows():
    adata = cells(src=[True] * 2, drug=["vehicle"] * 2)
    condition = GroupConditionConfig(columns=["drug"], encoding=OneHotEncoderConfig(categories=("a", "b")))
    dm = manager(source="src", target_group_by=["drug"], conditions={"drug": condition})
    assert dm.get_data_dimensionalities(adata).condition_reps_dims == {"drug": 2}


def test_obs_accessors_round_trip_as_column_names():
    adata = cells(
        is_control=[True] * 4 + [False] * 4,
        donor="a",
        run="r",
        drug=["ctrl"] * 4 + ["D"] * 4,
        split=["all"] * 4 + ["train"] * 4,
    )
    adata.uns["drug"] = {"D": np.ones(2)}
    config = DataManagerConfig(
        target_sample_rep=A.X,
        source=A.obs["is_control"],
        source_group_by=[A.obs["run"]],
        target_group_by=[A.obs["drug"]],
        match_on=[A.obs["donor"]],
        split_by=A.obs["split"],
        conditions={"drug": GroupConditionConfig(columns=[A.obs["drug"]], encoding="drug")},
    )
    spec = config.to_spec()
    assert spec["source"] == "is_control"
    assert spec["conditions"]["drug"]["columns"] == ["drug"]
    restored = DataManagerConfig.from_spec(spec).build()
    assert restored.source_partition_cols == ("is_control", "split", "donor", "run")
    assert restored.target_partition_cols == ("is_control", "split", "donor", "drug")
    batch = next(iter(restored.get_dataloaders(adata, batch_size=4)["train"]))
    assert (batch["source_state"] < 4).all() and (batch["target_state"] >= 4).all()
    for selector in (A.obs["is_control"], {A.obs["drug"]: "ctrl"}):
        [(batch, key)] = restored.get_eval_loader(adata, source=selector, split="train")
        assert key == ("a", "D")
        assert batch["n_obs"] == 4
    assert DataManagerConfig(target_sample_rep=A.X, source={A.obs["drug"]: "ctrl"}).to_spec()["source"] == {
        "drug": "ctrl"
    }


@pytest.mark.parametrize(
    ("sampling", "match"),
    [
        ({"source": A.var["x"]}, r"A\.obs"),
        ({"source": {A.var["x"]: True}}, r"A\.obs"),
        ({"target_group_by": [A.obsm["x"]]}, r"A\.obs"),
        ({"split_by": A.X}, r"A\.obs"),
        ({"source": {A.obs["flag"]: "yes", "flag": "no"}}, "same column twice"),
        ({"source": "src", "match_on": ["split"], "split_by": "split"}, "separate"),
        ({"source_group_by": ["run"]}, "source_group_by requires source"),
    ],
)
def test_an_inconsistent_config_is_refused(sampling, match):
    with pytest.raises(ValueError, match=match):
        DataManagerConfig(target_sample_rep=A.X, **sampling)


@pytest.mark.parametrize(
    ("sampling", "error", "match"),
    [
        ({"source": {"donor": "a"}}, ValueError, "Missing source selector"),
        ({"source": "flag"}, TypeError, "boolean"),
        ({"source": A.obs["flag"]}, TypeError, "boolean"),
        ({"source": "src", "match_on": ["donor"]}, ValueError, "Missing observation value"),
        ({"conditions": {"v": SourceConditionConfig(A.obsm["v"])}}, ValueError, "no source cells"),
    ],
)
def test_unusable_selector_data_is_refused(sampling, error, match):
    adata = cells(src=[True, False], donor=["a", None], flag=["yes", "no"])
    adata.obsm["v"] = np.ones((2, 1), dtype=np.float32)
    with pytest.raises(error, match=match):
        manager(**sampling).get_eval_loader(adata)


def test_no_matching_source_is_refused():
    adata = cells(src=[True, False], donor=["a", "b"])
    dm = manager(source="src", match_on=["donor"])
    for build in (dm.get_dataloaders, dm.get_eval_loader):
        with pytest.raises(ValueError, match=r"No eligible source observations matching \('donor',\) for \{\('b',\)\}"):
            build(adata)


def test_integer_split_labels_select_by_value():
    adata = cells(src=[True, False] * 4, split=[0, 0, 1, 1] * 2)
    dm = manager(source="src", split_by="split")
    assert set(dm.get_dataloaders(adata, batch_size=1)) == {"0", "1"}
    [(batch, _)] = dm.get_eval_loader(adata, split=0)
    assert batch["n_obs"] == 2


def test_split_selection_errors():
    sources_only = cells(src=[True] * 4, split=["train", "test"] * 2)
    dm = manager(source="src", split_by="split")
    with pytest.raises(ValueError, match="No eligible target observations"):
        dm.get_dataloaders(sources_only)
    with pytest.raises(ValueError, match="No eligible target observations"):
        manager(source="src").get_eval_loader(cells(src=[True] * 4))
    with pytest.raises(ValueError, match="requires split_by"):
        manager(source="src").get_eval_loader(sources_only, split="train")
    with pytest.raises(ValueError, match="Unknown split 'val'"):
        dm.get_eval_loader(cells(src=[True, False], split=["train"] * 2), split="val")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"chunk_size": 0}, "chunk sizes must be positive"),
        ({"source_chunk_size": 0}, "chunk sizes must be positive"),
        ({"source_in_memory": False, "source_chunk_size": 4}, "source_chunk_size=4 exceeds batch_size=2"),
    ],
)
def test_invalid_chunk_sizes_are_refused(kwargs, match):
    adata = cells(src=[True] * 8 + [False] * 8)
    with pytest.raises(ValueError, match=match):
        manager(source="src").get_dataloaders(adata, batch_size=2, **kwargs)


def test_an_unpaired_loader_ignores_source_chunk_size():
    loader = manager().get_dataloaders(cells(drug=["a"] * 8), batch_size=2, source_chunk_size=4)["train"]
    assert next(iter(loader))["target_state"].shape == (2, 1)
