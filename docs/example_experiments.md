# Example experiments

Use `DataManagerConfig` to describe which source populations can supply each target population.
The examples show sampling arguments only. Each also needs `target_sample_rep`, and `conditions` for model inputs.

```python
from anndata.acc import A
from sckitflow.data import DataManagerConfig
```

## What sampling can express

- `source` makes each cell a source or a target, by a boolean column or a mapping of
  columns to values. Omit it to generate from noise.
- Targets form groups by `match_on` and `target_group_by`, sources by `match_on` and
  `source_group_by`. Without grouping, a side forms one pool.
- A batch is one target group with the sources whose `match_on` values are equal to its own.
- With `split_by`, a split uses the rows labelled with its name or `all`. Two labels are
  reserved: `all` marks rows every split uses, and `train` is the split trained on.

So a target can draw from any sources you can name by equal column values. If you can write
a column that says which sources each target may use, put it in `match_on`. Explicit
source-target pairs work this way.

Equal values divide the sources into separate pools, so these are out of reach:

- a source in two pools, such as time point t drawing controls from t-1 and from t;
- matching by distance, a window or a range;
- one group whose rows have different partition keys, see [Not yet supported](#not-yet-supported).

## CellFlow perturbation prediction

### Single drugs

Each drug draws from the same pool of untreated cells.

```python
config = DataManagerConfig(source={A.obs["drug"]: "DMSO"}, target_group_by=A.obs[["drug"]])
```

### Donor-matched cytokines

In a PBMC experiment, each cytokine draws untreated cells from the same donor.
Including `donor` in `match_on` also separates the target populations by donor.

```python
config = DataManagerConfig(
    source=A.obs["is_control"],
    target_group_by=A.obs[["cytokine"]],
    match_on=A.obs[["donor"]],
)
```

### Drug combinations

In ComboSciPlex, each combination defines one target population. All combinations share one control pool.

```python
config = DataManagerConfig(
    source=A.obs["is_control"],
    target_group_by=A.obs[["drug_1", "drug_2"]],
)
```

### Dose response by cell line

Separate treated cells by drug and dose. Pool controls within each cell line.

```python
config = DataManagerConfig(
    source=A.obs["is_control"],
    target_group_by=A.obs[["drug", "dose"]],
    match_on=A.obs[["cell_line"]],
)
```

### Time-matched genetic perturbations

For each zebrafish perturbation, draw controls observed at the same time point.

```python
config = DataManagerConfig(
    source=A.obs["is_control"],
    target_group_by=A.obs[["gene_target_1", "gene_target_2"]],
    match_on=A.obs[["timepoint"]],
)
```

### Development from a common starting point

Use only the earliest controls as sources. Later controls and perturbed cells are targets.
Time now distinguishes targets without restricting the source pool.

```python
config = DataManagerConfig(
    source=A.obs["first_t_control"],
    target_group_by=A.obs[["gene_target_1", "gene_target_2", "timepoint"]],
)
```

## Marker imputation and modality translation

### Two marker panels

Map cells measured with a small panel to the distribution measured with a larger panel.
The panels can contain different cells.

```python
config = DataManagerConfig(source={A.obs["panel"]: "small"})
```

### Donor-matched RNA to ATAC

Each donor's RNA cells supply that donor's ATAC population.

```python
config = DataManagerConfig(source={A.obs["modality"]: "RNA"}, match_on=A.obs[["donor"]])
```

### Pooled source batches

When the small panel spans several acquisition batches, leave `batch` out of the grouping.
One training batch can then contain cells from several acquisitions.

```python
config = DataManagerConfig(source={A.obs["panel"]: "small"})
```

### Separate source batches

To draw from one acquisition at a time, group only the sources by batch.

```python
config = DataManagerConfig(source={A.obs["panel"]: "small"}, source_group_by=A.obs[["batch"]])
```

### Separate batches on both sides

Keep acquisition batches separate within each modality. Any RNA batch can supply
any ATAC batch from the same donor, even when their batch identifiers differ.

```python
config = DataManagerConfig(
    source={A.obs["modality"]: "RNA"},
    source_group_by=A.obs[["rna_batch"]],
    target_group_by=A.obs[["atac_batch"]],
    match_on=A.obs[["donor"]],
)
```

### Cell-type-matched imputation

When annotations are available on both panels, match cells by donor and cell type.

```python
config = DataManagerConfig(
    source={A.obs["panel"]: "small"},
    match_on=A.obs[["donor", "cell_type"]],
)
```

## Reference mapping

### Several batches to one atlas

Each training batch draws from one experimental batch and the common reference atlas.

```python
config = DataManagerConfig(source=A.obs["is_source"], source_group_by=A.obs[["batch"]])
```

### Cell-type-preserving batch correction

Map each experimental batch to the corresponding cell type in the atlas.
Reference cells of that type form a single pool.

```python
config = DataManagerConfig(
    source=A.obs["is_source"],
    source_group_by=A.obs[["batch"]],
    match_on=A.obs[["cell_type"]],
)
```

## Generation from noise

### Unconditional generation

Use all observations as one target population.

```python
config = DataManagerConfig()
```

### Generation by cell type

Draw one cell type per batch. To condition the model on cell type, also configure it as a model input.

```python
config = DataManagerConfig(target_group_by=A.obs[["cell_type"]])
```

## Not yet supported

A loader can sample a group from several stretches of rows with the same
[partition key](disk_layout.md). It cannot pool **different eligible keys** into one
sampling group. This applies to both in-memory and disk-backed data.

| Intended pool | Why the keys differ |
| --- | --- |
| All eligible controls for one donor | Some controls are shared (`all`) and others are training-only (`train`). Both labels qualify during training. |
| One reference population for a cell type | Some reference cells are shared and others are validation-only. Both labels qualify during validation. |
| Two target panels pooled together | With `source={A.obs["panel"]: "small"}`, the target rows carry two values of the selector column, `medium` and `large`. |

For the last case, use `source=A.obs["is_source"]` if both target panels belong in
one pool and have compatible representations. Both then have the same selector value,
`False`. A wholly shared reference also works because it has just one label, `all`.
