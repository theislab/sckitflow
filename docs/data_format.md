# Input data

A `DataManagerConfig` describes how to read one or more AnnData objects.

**Grouping by a column does not automatically pass it to the model.** Use `group_by` to decide
which cells form a batch, `control` and `match_on` (or `pairs`) to select source cells, and
`conditions` to choose the model's named conditioning inputs.

## Layout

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

Here `cell_line` affects sampling and matching only. The model receives `drug` once per batch,
`dose` per target cell and `voltage` per source cell. A row with `drug1="aspirin"` and
`drug2="control"` contributes a single drug vector. The empty slot needs no embedding.

A source condition requires selected source cells. A categorical column must have a value on every
row of its own side. For continuous values, use an array such as `A.obsm["dose"]`.
The manager stores encoded columns on shallow copies under `_sckitflow_<name>` and rejects collisions.

## Two voltages, one target

Suppose the following rows summarize groups of cells in `.obs`. The two control populations
were measured at different voltages. Both can supply source cells for the same treated population.

| `cell_line` | `drug` | `voltage` | Cells | Role |
| --- | --- | --- | ---: | --- |
| A549 | control | v0 | 64 | Source |
| A549 | control | v1 | 64 | Source |
| A549 | aspirin | target_panel | 128 | Target |

Here `target_panel` is a placeholder for the target measurement setting. The source encoder
only reads the first two populations. When grouping by voltage, provide a group label on every row.

### Pool the controls and tell the model each cell's voltage

```python
from anndata.acc import A
from sckitflow.data import DataManagerConfig, OneHotEncoderConfig, conditions

pooled = DataManagerConfig(
    target_sample_rep=A.X,
    group_by=("cell_line", "drug"),
    control={"drug": "control"},
    match_on=("cell_line",),
    conditions={
        "voltage": conditions.SourceConditionConfig(
            A.obs["voltage"], encoding=OneHotEncoderConfig(categories=("v0", "v1"))
        )
    },
)
```

Both voltages belong to one source group, `("A549", "control")`. A batch can include cells
from either voltage in any proportion. Each cell keeps its own voltage through matching.
Omit the `conditions` entry to pool the cells without providing voltage to the model.

### Keep the voltages separate for sampling

```python
separate = DataManagerConfig(
    target_sample_rep=A.X,
    group_by=("cell_line", "drug", "voltage"),
    control={"drug": "control"},
    match_on=("cell_line",),
)
```

The two control groups both match the target because `match_on` compares only `cell_line`.
During training, the sampler picks **one eligible source group per batch**. During evaluation,
the loader pools rows from all eligible groups before subsampling and aligning to the target
row count. A cap or truncation can leave only one voltage in the result.

This configuration gives the model no voltage condition. Add `conditions=pooled.conditions`
to keep the groups separate and also supply voltage to the model. Adding `voltage` to
`match_on` here would leave the target without a matching source.

| Goal | Include voltage in `group_by`? | Add a voltage `SourceConditionConfig`? |
| --- | --- | --- |
| Pool cells and ignore voltage | No | No |
| Pool cells and encode voltage per cell | No | Yes |
| Sample one voltage per training batch | Yes | No |
| Sample one voltage per training batch and encode it | Yes | Yes |

None of these choices guarantees a 50/50 mix in every batch. That requires a sampler that
draws a quota from each source group and combines the rows before matching.

### List the eligible sources explicitly

Use `pairs` when you want to name exactly which groups can supply a target. Each entry is
`(source, target)`, with both keys in `group_by` order. **Repeat the target** to give it two
eligible source groups.

```python
target = ("A549", "aspirin", "target_panel")
fixed = DataManagerConfig(
    target_sample_rep=A.X,
    group_by=("cell_line", "drug", "voltage"),
    pairs=(
        (("A549", "control", "v0"), target),
        (("A549", "control", "v1"), target),
    ),
    conditions=pooled.conditions,
)
```

For the 128 target cells above, an uncapped evaluation uses all 64 v0 and 64 v1 cells.
A training batch of 64 uses either 64 v0 or 64 v1 cells. Remove the second pair to use
only v0. Remove `conditions=pooled.conditions` to keep the same sampling without encoding voltage.

- Only listed groups participate. Each source can have one target. A group cannot be both
  a source and a target, so chains such as A → B → C are invalid.
- Explicit pairs determine matching. `control` can still mark empty group-condition slots.
- In YAML, write `pairs` as a list of pairs. For a runtime override, pass a source-to-target
  mapping such as `pairs=dict(fixed.pairs)` to `get_eval_loader` or `predict_adata`.

```yaml
group_by: [cell_line, drug, voltage]
pairs:
  - [[A549, control, v0], [A549, aspirin, target_panel]]
  - [[A549, control, v1], [A549, aspirin, target_panel]]
```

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

You can omit `version` in YAML. Each component uses its installed schema, including nested conditions and
encoders. To pin the versions for reproducibility, save the output of `to_spec()`.

```yaml
data:
  type: sckitflow.data_manager
  target_sample_rep: [layers, lognorm]
  rep_lin: [obsm, X_pca]
  group_by: [cell_line, drug1, drug2]
  control: {drug1: control, drug2: control}
  match_on: [cell_line]
  conditions:
    drug: {type: sckitflow.condition.group, columns: [drug1, drug2], encoding: drug_embedding}
    dose: {type: sckitflow.condition.target, ref: [obsm, dose]}
    voltage:
      type: sckitflow.condition.source
      ref: [obs, voltage]
      encoding: {type: sckitflow.group_encoder.one_hot, categories: [v0, v1]}
```

## Selecting controls

The manager identifies controls from the supplied AnnData objects.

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
