"""Integration checks for role-specific grouping, splitting and chunked reads."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from anndata.acc import A

from sckitflow.data import DataManager, DataManagerConfig, GroupConditionConfig, SourceConditionConfig


def cells(**columns):
    obs = pd.DataFrame(columns)
    obs.index = obs.index.astype(str)
    return AnnData(np.arange(len(obs), dtype=np.float32)[:, None], obs=obs)


@pytest.mark.parametrize("shared", ["source", "target", "neither", "both"])
def test_split_membership_on_both_sides(shared):
    labels = ["train", "test"] * 8
    common = ["all"] * len(labels)
    adata = cells(
        is_source=[True] * 16 + [False] * 16,
        split=(common if shared in ("source", "both") else labels)
        + (common if shared in ("target", "both") else labels),
    )
    dm = DataManager(source="is_source", split_by="split")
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


@pytest.mark.parametrize("memory", [False, True])
def test_role_specific_files_and_chunks(memory):
    donor = ["a"] * 16 + ["b"] * 16
    src = cells(panel="RNA", donor=donor, run=([1] * 8 + [2] * 8) * 2)
    tgt = cells(panel="ATAC", donor=donor, plate=(["p"] * 8 + ["q"] * 8) * 2)
    dm = DataManager(source={"panel": "RNA"}, source_group_by=["run"], target_group_by=["plate"], match_on=["donor"])
    dm = DataManagerConfig.from_spec(dm.config.to_spec()).build()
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


@pytest.mark.parametrize("side", ["source", "target"])
def test_multiple_eligible_keys(side):
    adata = cells(src=[True, True, False, False], split=["train"] * 4)
    adata.obs.loc["0" if side == "source" else "2", "split"] = "all"
    dm = DataManager(source="src", split_by="split")
    with pytest.raises(ValueError, match=f"Multiple eligible partitions for {side}"):
        dm.get_dataloaders(adata)
    with pytest.raises(ValueError, match=f"Multiple eligible partitions for {side}"):
        dm.get_eval_loader(adata, split="train")


def test_boolean_selector_pools_panels():
    adata = cells(panel=["small", "medium", "large"], src=[True, False, False])
    with pytest.raises(ValueError, match="Multiple eligible partitions for target"):
        DataManager(source={"panel": "small"}).get_dataloaders(adata)
    with pytest.raises(TypeError, match="boolean"):
        DataManager(source="panel").get_eval_loader(adata)
    [(batch, _)] = DataManager(source="src").get_eval_loader(adata)
    assert batch["n_obs"] == 2


def test_no_matching_source():
    adata = cells(src=[True, False], donor=["a", "b"])
    dm = DataManager(source="src", match_on=["donor"])
    for build in (dm.get_dataloaders, dm.get_eval_loader):
        with pytest.raises(ValueError, match="No eligible source"):
            build(adata)


def test_repeated_runs_preserve_backed_row_indices(tmp_path):
    import zarr

    labels = ["train", "test", "train", "test"]
    adata = cells(src=np.repeat([True, False], 16), split=np.repeat(labels * 2, 4))
    disk = zarr.open_array(tmp_path / "data.zarr", mode="w", shape=adata.shape, chunks=(4, 1), dtype="float32")
    disk[:] = adata.X
    adata.X = disk
    dm = DataManager(source="src", split_by="split")
    loaders = dm.get_dataloaders(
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


def test_split_selects_original_files_and_eval_group_size():
    parts = [cells(src=[src] * 8, split=[label] * 8) for label in ("train", "test") for src in (True, False)]
    dm = DataManager(source="src", split_by="split")
    batch = next(iter(dm.get_dataloaders(parts, batch_size=4, return_index=True)["test"]))
    assert (batch["source_dataset"] == 2).all() and (batch["target_dataset"] == 3).all()
    [(batch, _)] = dm.get_eval_loader(parts, split="test", require_target_state=False, max_per_group=3)
    assert batch["n_obs"] == 3
    with pytest.raises(ValueError, match="Unknown split"):
        dm.get_eval_loader(parts, split="val")


def test_condition_encoding_is_independent_of_role():
    adata = cells(src=[True, False, False], drug=["vehicle", "vehicle", "treated"])
    adata.uns["drug"] = {"treated": np.ones(2)}
    dm = DataManager(
        source="src",
        target_group_by=["drug"],
        conditions={"drug": GroupConditionConfig(columns=["drug"], encoding="drug", empty_value="vehicle")},
    )
    sizes = {key: batch["target_group_data"]["drug"].shape[1] for batch, key in dm.get_eval_loader(adata)}
    assert sizes == {("treated",): 1, ("vehicle",): 0}


def test_obs_accessors_round_trip_as_column_names():
    adata = cells(
        is_control=[True] * 4 + [False] * 4,
        donor="a",
        run="r",
        drug=["ctrl"] * 4 + ["D"] * 4,
        split=["all"] * 4 + ["train"] * 4,
    )
    adata.uns["drug"] = {"D": np.ones(2)}
    dm = DataManager(
        source=A.obs["is_control"],
        source_group_by=[A.obs["run"]],
        target_group_by=[A.obs["drug"]],
        match_on=[A.obs["donor"]],
        split_by=A.obs["split"],
        conditions={"drug": GroupConditionConfig(columns=[A.obs["drug"]], encoding="drug")},
    )
    spec = dm.config.to_spec()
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
    assert DataManager(source={A.obs["drug"]: "ctrl"}).config.to_spec()["source"] == {"drug": "ctrl"}


@pytest.mark.parametrize(
    "kwargs",
    [{"source": A.var["x"]}, {"source": {A.var["x"]: True}}, {"target_group_by": [A.obsm["x"]]}, {"split_by": A.X}],
)
def test_sampling_columns_require_obs(kwargs):
    with pytest.raises(ValueError, match=r"A\.obs"):
        DataManager(**kwargs)


def test_accessor_must_be_boolean_and_unambiguous():
    adata = cells(flag=["yes", "no"])
    with pytest.raises(TypeError, match="boolean"):
        DataManager(source=A.obs["flag"]).get_eval_loader(adata)
    with pytest.raises(ValueError, match="same column twice"):
        DataManager(source={A.obs["flag"]: "yes", "flag": "no"})


def test_split_only_sources_carry_builds_no_loader():
    adata = cells(src=[True] * 8 + [False] * 8, split=["train", "test"] * 4 + ["train"] * 8)
    assert set(DataManager(source="src", split_by="split").get_dataloaders(adata, batch_size=4)) == {"train"}


def test_eval_validates_only_requested_split():
    adata = cells(drug=["a", "a", "b"], split=["all", "train", "test"])
    dm = DataManager(target_group_by=["drug"], split_by="split")
    assert {key for _, key in dm.get_eval_loader(adata, split="test")} == {("a",), ("b",)}
    with pytest.raises(ValueError, match="Multiple eligible partitions for target"):
        dm.get_eval_loader(adata, split="train")


def test_source_only_dataset_requires_targets():
    adata = cells(src=[True] * 8, split=["train", "test"] * 4)
    with pytest.raises(ValueError, match="No eligible target observations"):
        DataManager(source="src", split_by="split").get_dataloaders(adata, batch_size=4)


@pytest.mark.parametrize(("zero", "empty_value"), [(0, 0), (0, "0"), (0.0, 0)])
def test_empty_value_matches_numeric_or_string(zero, empty_value):
    adata = cells(src=[True] * 4 + [False] * 8, dose=[zero] * 8 + [1] * 4)
    adata.uns["dose"] = {1: np.ones(2)}
    condition = GroupConditionConfig(columns=["dose"], encoding="dose", empty_value=empty_value)
    dm = DataManager(source="src", target_group_by=["dose"], conditions={"dose": condition})
    sizes = {key: batch["target_group_data"]["dose"].shape[1] for batch, key in dm.get_eval_loader(adata)}
    assert sizes == {(0,): 0, (1,): 1}


def test_unpaired_loader_ignores_source_chunk_size():
    adata = cells(drug=["a"] * 8)
    loader = DataManager().get_dataloaders(adata, batch_size=2, source_chunk_size=4)["train"]
    assert next(iter(loader))["target_state"].shape == (2, 1)


def test_source_chunk_larger_than_batch():
    adata = cells(src=[True] * 8 + [False] * 8)
    with pytest.raises(ValueError, match="source_chunk_size=4 exceeds batch_size=2"):
        DataManager(source="src").get_dataloaders(adata, batch_size=2, source_in_memory=False, source_chunk_size=4)


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        (lambda a: DataManager(DataManagerConfig(target_sample_rep=A.X), source="src"), TypeError, "not both"),
        (lambda a: DataManager(source="src", match_on=["split"], split_by="split"), ValueError, "separate"),
        (lambda a: DataManager(source={"donor": "a"}).get_eval_loader(a), ValueError, "Missing source selector"),
        (lambda a: DataManager(source="src").get_eval_loader(a, split="train"), ValueError, "requires split_by"),
        (
            lambda a: DataManager(conditions={"v": SourceConditionConfig(A.obsm["v"])}).get_eval_loader(a),
            ValueError,
            "no source cells",
        ),
    ],
)
def test_invalid_schema_or_data(build, error, match):
    adata = cells(src=[True, False], donor=["a", None], split=["train"] * 2)
    adata.obsm["v"] = np.ones((2, 1), dtype=np.float32)
    with pytest.raises(error, match=match):
        build(adata)
