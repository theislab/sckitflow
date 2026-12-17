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
| Group inputs | `group_by` columns | `conditions` | `GroupConditionConfig` encodes one set per batch. A slot holding its column's control value is omitted. |
| Per-cell inputs | `A.X`, `A.layers[key]`, `A.obsm[key]` or `A.obs[col]` | `conditions` | `SourceConditionConfig` and `TargetConditionConfig` read arrays directly or encode a categorical column on the selected rows. |
| Response covariates | `A.X`, `A.layers[key]` or `A.obsm[key]` | `target_continuous_covs` | Continuous, streamed per observation alongside the target, keyed by `key`. |
| Coupling representations | `A.X`, `A.layers[key]` or `A.obsm[key]` | `rep_lin`, `source_rep_quad`, `target_rep_quad` | What an OT-matched method matches on. Nothing is streamed unless named; a matched method with none raises. |
| Split | `A.obs[split_by]` | `split_by` | Written before the data reaches a run, e.g. by [flowrun](https://github.com/selmanozleyen/flowrun)'s split step: the split is the experiment's choice, not the model's. A `"split"` column the schema does not declare is an error. |

A column may be sampled on and not fed (`group_by` alone), fed per observation and not sampled on (an `.obs` column
condition), or both (in `group_by` and a group condition).

## Named conditions

Each key in `conditions` names an input to the model. Put the encoding next to the columns it applies to.
Group conditions and categorical `.obs` columns require an encoder with a fixed vocabulary or the key of
an `.uns` table mapping each value to a vector. Arrays already contain the model inputs and take no encoding.

```python
from anndata.acc import A
from sckitflow.data import DataManagerConfig, OneHotEncoderConfig, conditions

config = DataManagerConfig(
    target_sample_rep=A.X,
    group_by=("cell_line", "drug1", "drug2"),
    control={"drug1": "control", "drug2": "control"},
    match_on=("cell_line",),
    conditions={
        "drug": conditions.GroupConditionConfig(columns=("drug1", "drug2"), encoding="drug_embedding"),
        "dose": conditions.TargetConditionConfig(A.obsm["dose"]),
        "voltage": conditions.SourceConditionConfig(
            A.obs["voltage"], encoding=OneHotEncoderConfig(categories=("v0", "v1"))
        ),
    },
)
```

A source condition requires selected source cells. A categorical column must have a value on every
row of its own side. For continuous values, use an array such as `A.obsm["dose"]`.
The manager stores encoded columns on shallow copies under `_sckitflow_<name>` and rejects collisions.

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
  conditions:
    drug: {type: sckitflow.condition.group, version: 1, columns: [drug1, drug2], encoding: drug_embedding}
    dose: {type: sckitflow.condition.target, version: 1, ref: [obsm, dose]}
    voltage:
      type: sckitflow.condition.source
      version: 1
      ref: [obs, voltage]
      encoding: {type: sckitflow.group_encoder.one_hot, version: 1, categories: [v0, v1]}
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
