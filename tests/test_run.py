import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from anndata import AnnData
from scipy.sparse import csr_matrix

from sckitflow.run import main


def test_yaml_run_scores_only_test_conditions(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    for i, genes in enumerate((["a", "b", "c"], ["b", "a", "d"])):
        adata = AnnData(
            X=csr_matrix(rng.random((12, 3), dtype=np.float32)),
            obs=pd.DataFrame(
                {
                    "drug": ["control"] * 4 + ["drug"] * 8,
                    "slot": ["control"] * 4 + ["padding"] * 8,
                    "split": ["train"] * 8 + ["test"] * 4,
                },
                index=[f"{i}:{row}" for row in range(12)],
            ),
            var=pd.DataFrame(index=genes),
        )
        adata.write_zarr(tmp_path / f"part{i}.zarr")

    model = yaml.safe_load((Path(__file__).parents[1] / "docs/configs/cellflow.yaml").read_text())
    model["data"] = {
        "type": "data_manager",
        "target_sample_rep": "X",
        "categorical_conditions": {"drug": ["drug", "slot"]},
        "categorical_padding": {"slot": "padding"},
        "categorical_reps": {"drug": "drug"},
        "control_values_dict": {"drug": "control"},
        "groups": ["dataset"],
        "match_only_groups": ["dataset"],
        "split_by": "split",
        "leaf_weighting": {"type": "leaf_weighting.group_uniform", "by": ["dataset"]},
    }
    enc = model["module"]["condition_encoder"]
    enc["categorical_input_layers"] = {"drug": enc["categorical_input_layers"]["drug"]}
    model["training"] = {"type": "training_method.cfm"}
    model["inference"] = {"type": "inference_method.ode", "n_steps": 2}
    path = tmp_path / "run.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "sources": [{"path": f"part{i}.zarr", "obs": {"dataset": f"d{i}"}} for i in range(2)],
                "output": "out",
                "shared_features": 2,
                "encodings": {"drug": {"one_hot": "drug", "categories": ["control", "drug"]}},
                "model": model,
                "fit": {"steps": 2, "batch_size": 4, "lr": 0.001, "accelerator": "cpu", "validation_batches": 0},
                "evaluation": {"target_cells": 2, "control_cells": 2, "measured": "X"},
            }
        )
    )
    monkeypatch.setattr("sys.argv", ["sckitflow", "train", str(path)])
    main()
    out = tmp_path / "out"
    assert (out / "model/module/model.safetensors").exists()
    score = json.loads((out / "test_metrics.json").read_text())
    assert score["n_conditions"] == 2

    monkeypatch.setattr("sys.argv", ["sckitflow", "evaluate", str(path)])
    main()
    assert json.loads((out / "test_metrics.json").read_text()) == score
