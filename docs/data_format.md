# Input data

A run reads one `AnnData`. Its schema, `DataManagerConfig` (`run.data.manager` in a run spec), names where
everything lives; nothing is inferred from the data.

## Layout

A schema answers two questions apart. **Sampling** decides which cells form a batch and which sources a target
draws; nothing of it reaches the model. **Conditioning** is what the model sees, each condition under a name: the key
of the condition encoder's input layer.

| What | Where | Schema field | Requirement |
| --- | --- | --- | --- |
| State | `A.X`, `A.layers[key]` or `A.obsm[key]` | `target_sample_rep` | One float matrix, the same width for every cell. |
| Strata | `A.obs[col]` | `group_by` | A batch is one combination of these columns' values. |
| Controls | values of `group_by` columns | `control` | `{column: value}`: the groups holding them are the sources. |
| Matching | `group_by` columns | `match_on` | A target draws the controls sharing its values here, e.g. `cell_line`. |
| Group conditions | `group_by` columns | `group_conditions` | `{name: columns}`, encoded once per batch; several columns form a set, e.g. `drug: [drug1, drug2]` for combinations. |
| Per-observation conditions | `A.X`, `A.layers[key]`, `A.obsm[key]` or `A.obs[col]` | `target_obs_conditions`, `source_obs_conditions` | `{name: reference}` of each target or source cell. An array is used as it is; an `.obs` column, a categorical (not floats) without missing values, is encoded per row. A source's are read only where the sources are. |
| Encodings | `A.uns[key]`, or an encoder | `encodings` | Required for every group condition and `.obs` column condition: the key of a table, a dict from each value to a vector (`(d,)` or `(1, d)`) or a DataFrame with one row per value, all of one width; or an encoder listing its categories, e.g. `OneHotEncoderConfig(categories=[...])`. A group condition's slot holding its column's control value is empty and leaves the set, e.g. `drug2 == "control"` for a single drug, and needs no entry; a control encodes as the empty set. |
| Response covariates | `A.X`, `A.layers[key]` or `A.obsm[key]` | `target_continuous_covs` | Continuous, streamed per observation alongside the target, keyed by `key`. |
| Coupling representations | `A.X`, `A.layers[key]` or `A.obsm[key]` | `rep_lin`, `source_rep_quad`, `target_rep_quad` | What an OT-matched method matches on. Nothing is streamed unless named; a matched method with none raises. |
| Split | `A.obs[split_by]` | `split_by` | Written before the data reaches a run, e.g. by [flowrun](https://github.com/selmanozleyen/flowrun)'s split step: the split is the experiment's choice, not the model's. A `"split"` column the schema does not declare is an error. |

A column may be sampled on and not fed (`group_by` alone), fed per observation and not sampled on (an `.obs` column
condition), or both (in `group_by` and a group condition).

## Naming arrays

The fields that name an array take an [`anndata.acc`](https://anndata.readthedocs.io/en/latest/generated/anndata.acc.html)
reference in Python and, in a YAML or JSON config, its JSON list (`A.to_json`), as annchain writes fields:

| Config list | Reference |
| --- | --- |
| `[layers, null]` | `A.X` |
| `[layers, counts]` | `A.layers["counts"]` |
| `[obsm, X_pca]` | `A.obsm["X_pca"]` |
| `[obs, voltage]` | `A.obs["voltage"]` (per-observation conditions only) |

Strings such as `obsm.X_pca` are rejected. Response covariates are keyed by their array key, `A.X` by `X`;
conditions by their name.

```yaml
data:
  type: sckitflow.data_manager
  version: 1
  target_sample_rep: [layers, lognorm]
  rep_lin: [obsm, X_pca]
  group_by: [cell_line, drug1, drug2]
  control: {drug1: control, drug2: control}
  match_on: [cell_line]
  group_conditions: {drug: [drug1, drug2], cell_line: [cell_line]}
  target_obs_conditions: {dose: [obsm, dose]}
  encodings:
    drug: drug_embedding
    cell_line: {type: sckitflow.group_encoder.one_hot, version: 1, categories: [A549, K562]}
```

## Controls

Controls are not passed separately: they are cells of the same `AnnData`, picked out by the schema.

- `control` maps `group_by` columns to their control value. A cell is a control when every listed column
  holds its value (`drug1 == drug2 == "control"`).
- `pairs` names source and target groups outright instead, as tuples of `group_by` values.

A target is matched to controls sharing its `match_on` values. The training loader keeps **only the control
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
