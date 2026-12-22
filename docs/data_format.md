# Input data

A `DataManagerConfig` describes how to read one or more AnnData objects.

Use `source` to identify source cells. Group each side independently and use `match_on`
to match populations across sides. Only inputs in `conditions` reach the model.

## Layout

| What | Where | Schema field | Requirement |
| --- | --- | --- | --- |
| State | `A.X`, `A.layers[key]` or `A.obsm[key]` | `target_sample_rep` | One float matrix, the same width for every cell. |
| Populations | `A.obs[col]` | `source_group_by`, `target_group_by` | One group per combination on each side. |
| Sources | `A.obs[col]` | `source` | A boolean column or a mapping of columns to required values. |
| Matching | `A.obs[col]` | `match_on` | Include these columns in both groups and require equal values. |
| Group inputs | Target group columns | `conditions` | `GroupConditionConfig` encodes one set per batch. Slots equal to `empty_value` are omitted. |
| Per-cell inputs | `A.X`, `A.layers[key]`, `A.obsm[key]` or `A.obs[col]` | `conditions` | `SourceConditionConfig` and `TargetConditionConfig` read arrays directly or encode a categorical column on the selected rows. |
| Response covariates | `A.X`, `A.layers[key]` or `A.obsm[key]` | `target_continuous_covs` | Continuous, streamed per observation alongside the target, keyed by `key`. |
| Coupling representations | `A.X`, `A.layers[key]` or `A.obsm[key]` | `rep_lin`, `source_rep_quad`, `target_rep_quad` | What an OT-matched method matches on. Nothing is streamed unless named; a matched method with none raises. |
| Split | `A.obs[split_by]` | `split_by` | Written before the data reaches a run, e.g. by [flowrun](https://github.com/selmanozleyen/flowrun)'s split step: the split is the experiment's choice, not the model's. A `"split"` column the schema does not declare is an error. |

## Named conditions

Each key in `conditions` names an input to the model. Put the encoding next to the columns it applies to.
Group conditions and categorical `.obs` columns require an encoder with a fixed vocabulary or the key of
an `.uns` table mapping each value to a vector.
Use `A.uns["drug_embedding"]` or the string `"drug_embedding"`. Both save the same key in the spec.
Arrays already contain the model inputs and take no encoding.

```python
from anndata.acc import A
from sckitflow.data import DataManagerConfig, OneHotEncoderConfig, conditions

config = DataManagerConfig(
    target_sample_rep=A.X,
    target_group_by=A.obs[["drug1", "drug2"]],
    source={A.obs["drug1"]: "control", A.obs["drug2"]: "control"},
    match_on=A.obs[["cell_line"]],
    conditions={
        "drug": conditions.GroupConditionConfig(
            columns=A.obs[["drug1", "drug2"]],
            encoding=A.uns["drug_embedding"],
            empty_value="control",
        ),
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
    target_group_by=A.obs[["drug"]],
    source={A.obs["drug"]: "control"},
    match_on=A.obs[["cell_line"]],
    conditions={
        "voltage": conditions.SourceConditionConfig(
            A.obs["voltage"], encoding=OneHotEncoderConfig(categories=("v0", "v1"))
        )
    },
)
```

Both voltages belong to one source group, `("A549",)`. A batch can include cells
from either voltage in any proportion. Each cell keeps its own voltage through matching.
Omit the `conditions` entry to pool the cells without providing voltage to the model.

### Keep the voltages separate for sampling

```python
separate = DataManagerConfig(
    target_sample_rep=A.X,
    source_group_by=A.obs[["voltage"]],
    target_group_by=A.obs[["drug"]],
    source={A.obs["drug"]: "control"},
    match_on=A.obs[["cell_line"]],
)
```

The two control groups both match the target because `match_on` compares only `cell_line`.
During training, the sampler picks **one eligible source group per batch**. During evaluation,
the loader pools rows from all eligible groups before subsampling and aligning to the target
row count. A cap or truncation can leave only one voltage in the result.

This configuration gives the model no voltage condition. Add `conditions=pooled.conditions`
to keep the groups separate and also supply voltage to the model. Adding `voltage` to
`match_on` here would leave the target without a matching source.

| Goal | Include voltage in `source_group_by`? | Add a voltage `SourceConditionConfig`? |
| --- | --- | --- |
| Pool cells and ignore voltage | No | No |
| Pool cells and encode voltage per cell | No | Yes |
| Sample one voltage per training batch | Yes | No |
| Sample one voltage per training batch and encode it | Yes | Yes |

None of these choices guarantees a 50/50 mix in every batch. That requires a sampler that
draws a quota from each source group and combines the rows before matching.

## Predicting from observations

Once a model is built or loaded, pass the observations to transform directly to
`model.predict`. Training selectors and split labels do not filter these rows.
For example, a noise model conditioned on RNA can generate five protein samples
per RNA cell without a measured protein panel in the prediction call.

```python
pred = model.predict(rna, n_samples=5, batch_size=4096)
assert pred.n_obs == 5 * rna.n_obs
```

For a model with a drug condition, a mapping applies one setting to every cell.
A DataFrame applies **every row to every cell**, even if their lengths agree.

```python
import pandas as pd

single = model.predict(cells, conditions={"drug": "A"})
design = pd.DataFrame({"drug": ["A", "B"]}, index=["first", "second"])
both = model.predict(cells, conditions=design)
```

For one setting per cell, put the values in the configured fields on `cells`
and call `model.predict(cells)`. A mapping or table overrides group columns by
column name and target conditions by configured name. Source covariates such as
the measured voltage always come from the input. A model requiring no input
can draw samples with `model.predict(conditions=design, n_samples=100)`.

The output keeps individual draws in setting, input and sample order. In
`.obs`, `condition_idx` and `condition_id` record the design position and label,
`input_idx` and `source_obs_name` identify the input when present, and
`sample_idx` numbers draws from zero. A deterministic flow starting at a cell
or a reconstruction produces one result per input and setting. For evaluation
against matched populations, `predict_adata` still uses the evaluation loader
and can repeat or truncate inputs to match the target count.

### Guiding an inverse problem

A noise prior can use measurements with fewer features than the generated state.
Here each row of `measurements.X` contains a single observed coordinate. The
guidance function receives the velocity with its conditions already bound and
the corresponding batch of measurements. At each step it estimates the endpoint
and subtracts the gradient of a squared error from the velocity.

```python
import numpy as np
import torch


def guide(velocity, cells):
    observed = np.asarray(cells.X)

    def field(t, x):
        with torch.enable_grad():
            state = x.detach().requires_grad_()
            v = velocity(t, state)
            estimate = state + (1 - t) * v
            y = torch.as_tensor(observed, device=x.device, dtype=x.dtype)
            loss = 0.5 * (estimate[..., :1] - y).square().sum()
            (grad,) = torch.autograd.grad(loss, state)
            return (v - grad).detach()

    return field


samples = prior.predict(measurements, guidance=guide, n_samples=3, batch_size=256)
```

This example assumes dense measurements and a separate loss per observation.
A loss coupling observations depends on batching and grouping. The AnnData result
is detached. Use `model.inference_method.predict` directly for tensor inputs,
fixed latents or differentiation through the solve.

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
  target_group_by: [drug1, drug2]
  source: {drug1: control, drug2: control}
  match_on: [cell_line]
  conditions:
    drug: {type: sckitflow.condition.group, columns: [drug1, drug2], encoding: drug_embedding, empty_value: control}
    dose: {type: sckitflow.condition.target, ref: [obsm, dose]}
    voltage:
      type: sckitflow.condition.source
      ref: [obs, voltage]
      encoding: {type: sckitflow.group_encoder.one_hot, categories: [v0, v1]}
```

## Selecting sources

Use `source=A.obs["is_control"]` to select rows where the boolean column is true.
Use `A.obs[["drug", "dose"]]` for a list of columns and `A.obs[["drug"]]` for a list of one.
These arguments accept plain names too. Saved specs and YAML use the column names.

A mapping selects rows satisfying
all listed equalities. Other rows are targets. Omit `source` to generate from noise.
For explicit comparisons, prepare a common comparison column and include it in `match_on`.

`split_by` applies to both sides. Label shared references `all`, including controls that
previously carried `train` but served every split. Each named split on either side gets
a loader. With only shared rows, the manager builds one training loader.
Use `get_eval_loader(adata, split="test")` or `predict_adata(..., split="test")` to
apply the same selection during prediction. Omitting `split` predicts on the supplied data as a whole.

See [Example experiments](example_experiments.md) for mappings and
[Disk layout and partitions](disk_layout.md) for streaming options.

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
