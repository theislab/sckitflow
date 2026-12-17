# Input data

A run reads one `AnnData`. Its schema, `DataManagerConfig` (`run.data.manager` in a run spec), names where
everything lives; nothing is inferred from the data.

## Layout

| What | Where | Schema field | Requirement |
| --- | --- | --- | --- |
| State | `A.X`, `A.layers[key]` or `A.obsm[key]` | `target_sample_rep` | One float matrix, the same width for every cell. |
| Condition | `A.obs[col]` | `categorical_conditions` | Per condition level, one or more columns. Several columns form a set, e.g. `drug: [drug1, drug2]` for combinations. |
| Condition embeddings | `A.uns[rep]` | `categorical_reps` | A dict from each value in those columns to a vector, `(d,)` or `(1, d)`, or a DataFrame with one row per value; all of one width. A slot holding the level's control value (`control_values_dict`) is empty and leaves the set, e.g. `drug2 == "control"` for a single drug, and the control value needs no entry; a control encodes as the empty set. Without control values every value needs an entry. |
| Continuous condition covariates | `A.X`, `A.layers[key]` or `A.obsm[key]` | `continuous_conditions` | Per-cell arrays, keyed by `key` in the batch and in the condition encoder's `continuous_input_layers`. |
| Source condition covariates | `A.X`, `A.layers[key]` or `A.obsm[key]` | `source_continuous_conditions` | Per-cell arrays of the source cells (e.g. the instrument settings each was measured at), only where the sources are. Each follows its source cell through the matching and joins the target-side ones in the condition encoder's `continuous_input_layers` by `key`; no key on both sides. |
| Groups | `A.obs[col]` | `groups` | Columns controls are matched within, e.g. `cell_line`. |
| Group embeddings | `A.uns[rep]`, or an encoder | `groups_reps`, `groups_encoding` | Like condition embeddings, or an encoder with an explicit vocabulary. |
| Response covariates | `A.X`, `A.layers[key]` or `A.obsm[key]` | `target_continuous_covs` | Continuous, streamed per observation alongside the target, keyed by `key`. |
| Coupling representations | `A.X`, `A.layers[key]` or `A.obsm[key]` | `rep_lin`, `source_rep_quad`, `target_rep_quad` | What an OT-matched method matches on. Nothing is streamed unless named; a matched method with none raises. |
| Split | `A.obs[split_by]` | `split_by` | Written before the data reaches a run, e.g. by [flowrun](https://github.com/selmanozleyen/flowrun)'s split step: the split is the experiment's choice, not the model's. A `"split"` column the schema does not declare is an error. |

## Naming arrays

The fields that name an array take an [`anndata.acc`](https://anndata.readthedocs.io/en/latest/generated/anndata.acc.html)
reference in Python and, in a YAML or JSON config, its JSON list (`A.to_json`), as annchain writes fields:

| Config list | Reference |
| --- | --- |
| `[layers, null]` | `A.X` |
| `[layers, counts]` | `A.layers["counts"]` |
| `[obsm, X_pca]` | `A.obsm["X_pca"]` |

Strings such as `obsm.X_pca` are rejected. Covariates are keyed by their array key, `A.X` by `X`.

```yaml
data:
  type: sckitflow.data_manager
  version: 1
  target_sample_rep: [layers, lognorm]
  rep_lin: [obsm, X_pca]
  continuous_conditions: [[obsm, dose]]
```

## Controls

Controls are not passed separately: they are cells of the same `AnnData`, picked out by the schema.

- `control_values_dict` maps a condition level to its control value. A cell is a control when every
  column of every listed level holds that value (`drug1 == drug2 == "control"`).
- `matched_pairs` names source and target groups outright instead.

A target is matched to controls sharing its `groups` values. The training loader keeps **only the control
cells in memory**, shared by every split, and streams the rest; the memory cost is the number of controls
times the state width. Prediction reads them per group.

## Several AnnData

Wherever an `AnnData` is taken, a list of them is too, read as one dataset: their `.obs` are stacked in list
order with categories unioned, and the controls of any of them can serve the targets of any other. Every
file reading the state (`target_sample_rep`) must agree on its width and feature names, and a split column (`split_by`) must be in each. Each
`.uns` table the schema reads must be in at least one of them: its entries are merged, an entry in several
must be the same in each, and every value looked up must have one. A store holding only controls is just one more
entry. A store only needs the representations of the cells it holds: the target side reads the stores holding
targets and the source side the stores holding sources, so e.g. `source_rep_quad` can live only with the controls. The
sources may even have their own state rep, e.g. ATAC controls flowing into RNA targets: name it with
`source_sample_rep` (it cannot be told from the data, since two reps may have the same width). The files holding
sources then need only that rep, the files holding targets only `target_sample_rep`. A flow cannot start from it, so it
needs `generate_from_noise=True` and a source encoder (`NeuralVelocityConfig.source_encoder`), as GENOT does; the matching
needs a shared `rep_lin` or the quadratic terms alone. A saved model reloads with data
holding target cells, which fix the targets' state.
