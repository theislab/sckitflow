# Train from an experiment YAML

Keep each experiment YAML in the project that owns the data and split. Run it in the sckitflow environment.

```bash
sckitflow train experiment.yaml
sckitflow evaluate experiment.yaml
```

The `train` command saves a Hub model and the resolved `run.yaml` in the output directory. It also evaluates the model if the YAML includes an `evaluation` section. `evaluate` reloads the saved model and reruns the same evaluation.

| Field | Contents |
| --- | --- |
| `sources` | One or more entries with a `path` to an AnnData store. Add `overlays` to read annchain outputs alongside the base or `obs` to supply constant labels such as the dataset name. Reading overlays requires annchain in the training environment. |
| `output` | Run directory. Use `--output` to override it when launching a new run. |
| `model` | The [model configuration](configs/cellflow.yaml), including the `data` schema. |
| `fit` | `steps`, `batch_size`, `lr`, and optionally `optimizer`, `seed`, `accelerator`, `validation_batches`, and `validation_metrics`. |
| `encodings` | Optional lookup tables assigned to `.uns` in memory. An encoding can use `frame` for a stored DataFrame or `one_hot` for a categorical obs column. Supply `categories` to fix the one-hot vocabulary and order. A table can use `zero` to add missing zero-vector entries. |
| `in_memory` | Optional list of small representations to load once, such as `obsm.X_pca`. |
| `feature_panel` | Optional text file listing shared variables in model order. The selected `X` and layers are loaded into memory as dense arrays. For a small trial, `shared_features` selects that many variables from the intersection in the first source's order. |
| `evaluation` | Optional held-out split, draw seed, target and control sample sizes, measured gene representation, and decoder. |

Relative paths resolve from the YAML file's directory. The resolved YAML uses absolute paths and can be passed directly to `sckitflow evaluate`.

Declare the split column in `model.data.split_by`. Fitting uses target observations labelled `train` and optionally validates on `val`. The loader shares matched controls across splits. Enable Lightning checkpoints with `fit.checkpoint_every_n_steps` and resume a fit with `fit.resume_from`.

For multiple stores, put `dataset` and `cell_line` in `model.data.groups` to match controls within each dataset and cell line. Include them in `match_only_groups` when they should not enter the model's condition representation. Set `model.data.leaf_weighting.by: [dataset]` with `type: leaf_weighting.group_uniform` to give each dataset the same total sampling weight.

## Held-out evaluation

Set `evaluation.measured` to the measured gene profiles, with the same gene order as the decoder. By default, evaluation takes the gene axis from the store's `var_names`. Use `measured_names` for a representation with its own ordered gene axis. A latent-space flow can configure `decoder: {type: mlp, path: decoder.pt}` for a frozen MLP checkpoint containing weights and gene IDs. When a measured representation was written in the decoder's gene order, declare that layout with `measured_names: decoder`.

Evaluation sorts cells by observation name before making seeded draws for each condition. It reports gene-space delta Pearson correlation, an identity baseline, and `cells_sha1` for the measured target and control draws. Set `expected_cells_sha1` to verify a replication against the reference draws. Install `sckitflow[evaluation]` to use Scanpy for optional DEG Dice scores configured by `deg_top_k`.
