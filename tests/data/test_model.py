import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from anndata.acc import A
from pydantic import ValidationError
from tests.data.shared import with_split

from sckitflow import Model, ModelConfig
from sckitflow.core.methods import FlowConfig, IsotropicGaussianNoiseSamplerConfig
from sckitflow.core.methods.inference._ode import ODEInferenceConfig
from sckitflow.core.methods.training._cfm import CFMTrainingConfig
from sckitflow.core.nn.fields._velocity import NeuralVelocityConfig
from sckitflow.data import GroupConditionConfig
from sckitflow.data._datamodule import FlowDataModule
from sckitflow.data._group_encoders import OneHotEncoderConfig
from sckitflow.data._manager import DataManagerConfig
from sckitflow.training import predict_adata

from .conftest import CELL_LINES

SCHEMA = DataManagerConfig(
    target_sample_rep=A.X,
    target_group_by=("cell_line", "drug"),
    match_on=("cell_line",),
    conditions={
        "cell_line": GroupConditionConfig(
            columns=("cell_line",), encoding=OneHotEncoderConfig(categories=tuple(CELL_LINES))
        ),
        "drug": GroupConditionConfig(columns=("drug",), encoding="drug"),
    },
    split_by="split",
)
SPEC = ModelConfig(
    data=SCHEMA,
    module=NeuralVelocityConfig(),
    flow=FlowConfig(initial=IsotropicGaussianNoiseSamplerConfig()),
    training=CFMTrainingConfig(),
    inference=ODEInferenceConfig(n_steps=5),
)


def _split(adata: AnnData) -> AnnData:
    """The experiment's split, written before the data reaches the model."""
    return with_split(adata, cols=("cell_line", "drug"), labels=("train", "test"))


def test_model_round_trips(tmp_path, adata_small: AnnData):
    adata = _split(adata_small)
    model = SPEC.build(adata)
    model.save_pretrained(tmp_path)
    document = json.loads((tmp_path / "config.json").read_text())
    assert document["type"] == "sckitflow.model" and document["data"]["split_by"] == "split"
    assert document["data"]["conditions"]["cell_line"]["encoding"]["type"] == "sckitflow.group_encoder.one_hot"
    assert "library_name: sckitflow" in (tmp_path / "README.md").read_text()

    loaded = Model.from_pretrained(tmp_path, adata)
    assert loaded.spec == SPEC
    for k, v in model.module.state_dict().items():
        assert loaded.module.state_dict()[k].equal(v)
    assert loaded.inference_method is not None


def test_checkpoint_state_is_plain_data(tmp_path, adata_small: AnnData):
    """The schema travels as a spec, so the state loads without unpickling."""
    adata = _split(adata_small)
    model = SPEC.build(adata)
    datamodule = FlowDataModule(model.manager, model.dims, adata, batch_size=4)
    assert "test" in datamodule.val_names
    torch.save(datamodule.state_dict(), tmp_path / "state.pt")

    restored = FlowDataModule(datamodule.dm, datamodule.data_dims)
    restored.load_state_dict(torch.load(tmp_path / "state.pt", weights_only=True))
    assert restored.dm.config == datamodule.dm.config
    assert restored.data_dims.feature_names.equals(datamodule.data_dims.feature_names)
    assert restored.data_dims.state_dim == datamodule.data_dims.state_dim


def test_val_splits_pick_the_validation_loaders(adata_small: AnnData):
    """``val_splits`` keeps a held-out split out of validation, and travels with the state."""
    adata = _split(adata_small)
    model = SPEC.build(adata)
    held_out = FlowDataModule(model.manager, model.dims, adata, val_splits=(), batch_size=4)
    assert held_out.val_names == [] and held_out.val_dataloader() == []
    restored = FlowDataModule(model.manager, model.dims, adata)
    restored.load_state_dict(held_out.state_dict())
    assert restored.val_names == []
    with pytest.raises(KeyError, match="'val'"):
        FlowDataModule(model.manager, model.dims, adata, val_splits=("val",)).setup()


def test_val_pass_is_sized_by_its_own_split():
    """Unrelated train and test rows change neither the length nor the rows of a validation pass (#264)."""
    drawn = []
    for n_train, n_test in [(16, 0), (1024, 512)]:
        split = ["train"] * n_train + ["val"] * 32 + ["test"] * n_test
        names = [f"{s}{i - split.index(s)}" for i, s in enumerate(split)]  # position within the split
        adata = AnnData(np.zeros((len(split), 2), dtype=np.float32), obs=pd.DataFrame({"split": split}, index=names))
        manager = DataManagerConfig(target_sample_rep=A.X, split_by="split").build()
        datamodule = FlowDataModule.from_adata(
            adata, manager, val_splits=("val",), batch_size=16, loader_kwargs={"seed": 42, "return_index": True}
        )
        (loader,) = datamodule.val_dataloader()
        assert len(loader) == 2  # 32 val rows / 16, not all rows / 16
        drawn.append(adata.obs_names[np.concatenate([batch["target_row"].numpy() for batch in loader])].tolist())
    assert len(drawn[0]) == 32 and all(r.startswith("val") for r in drawn[0])
    assert drawn[1] == drawn[0]


def test_spec_loads_without_importing_sckitflow(tmp_path):
    """modelbinder finds the ``sckitflow.*`` ids, the surrogate ones included, through the entry point."""
    SPEC.save_folder(tmp_path)
    code = (
        "import sys; from modelbinder.pretrained import PretrainedConfig; from modelbinder.registry import ComponentConfig; "
        "assert 'sckitflow' not in sys.modules; "
        "readout = {'type': 'sckitflow.surrogate.readout.mean_samples'}; "
        "print(type(ComponentConfig.from_spec(readout)).__qualname__); "
        "print(type(PretrainedConfig.load_folder(sys.argv[1])[0]).__qualname__)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["MeanSamplesReadoutConfig", "ModelConfig"]


def test_from_pretrained_needs_a_model_with_module_weights(tmp_path, adata_small: AnnData):
    (tmp_path / "not_a_model").mkdir()
    (tmp_path / "not_a_model" / "config.json").write_text(json.dumps(SCHEMA.to_spec()))
    with pytest.raises(ValidationError):
        Model.from_pretrained(tmp_path / "not_a_model", adata_small)
    SPEC.save_folder(tmp_path / "no_weights")
    with pytest.raises(FileNotFoundError):
        Model.from_pretrained(tmp_path / "no_weights", adata_small)


def test_reload_keeps_the_training_vocabulary(tmp_path, adata_small: AnnData):
    """A reloaded model encodes each group as in training, even when the new data lacks one of them."""
    first, *rest = CELL_LINES
    without_first = adata_small[adata_small.obs["cell_line"] != first].copy()

    def encodings(model: Model) -> dict:
        cfg = model.manager.config
        return {
            line: cfg.conditions["cell_line"]
            .encode("cell_line", pd.DataFrame({"cell_line": [line]}), without_first.uns)
            .tolist()
            for line in rest
        }

    trained = SPEC.build(_split(adata_small))
    trained.save_pretrained(tmp_path)
    reloaded = Model.from_pretrained(tmp_path, _split(without_first))
    assert encodings(reloaded) == encodings(trained)
    assert reloaded.dims.condition_reps_dims == trained.dims.condition_reps_dims


def test_predict_needs_an_inference_method(adata_small: AnnData):
    model = SPEC.model_copy(update={"inference": None}).build(_split(adata_small))
    with pytest.raises(ValueError, match="no inference method"):
        predict_adata(model.manager, model.dims, model.inference_method, adata_small)
