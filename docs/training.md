# Training and inference

A model is a spec plus weights. This page follows one spec from {class}`~sckitflow.ModelConfig` to a trained
module and an {class}`~anndata.AnnData` of predictions.

## From spec to model

{class}`~sckitflow.ModelConfig` holds four configs: the data schema, the module, the training method and the
inference method. {meth}`~sckitflow.ModelConfig.build` reads the data's sizes into a
{class}`~sckitflow.data.DataDimensions` and sizes every part with it, so they cannot disagree on a width.

```python
model = spec.build(adata)
model.manager            # DataManager, from spec.data
model.dims               # DataDimensions of adata under that schema
model.module             # the velocity field, built from spec.module and dims
model.training_method    # SupportsTraining, e.g. CFMTraining
model.inference_method   # SupportsInference, e.g. ODEInference, or None
```

{meth}`~sckitflow.Model.save_pretrained` writes the spec as JSON and the weights as safetensors;
{meth}`~sckitflow.Model.from_pretrained` rebuilds the same model.

## From AnnData to `StepData`

{class}`~sckitflow.data.DataManager` turns the schema into loaders. {class}`~sckitflow.data.Loader` streams
one group per batch and yields a `StepData` dict of tensors. With $B$ cells in the batch and $D$ the width of
`target_sample_rep`:

| Key | Shape | Holds |
| --- | --- | --- |
| `target_state` | $(B, D)$ | the target cells, $x_1$ |
| `source_state` | $(B, D_\text{src})$ or `None` | the source cells, row-aligned with the targets |
| `target_coupling_lin`, `source_coupling_lin` | $(B, d)$ or `None` | `rep_lin`, read by the linear couplings |
| `target_coupling_quad`, `source_coupling_quad` | $(B, d)$ or `None` | `target_rep_quad` and `source_rep_quad` |
| `target_group_data` | `{name: (1, slots, d)}` | the group conditions, shared by the batch |
| `target_condition_data`, `source_condition_data` | `{name: (B, d)}` | per-cell conditions |
| `target_response_data` | `{name: (B, d)}` | covariates carried to the prediction, not read by the model |
| `n_obs` | `int` | the number of cells |

A field the schema does not set is `None`. {class}`~sckitflow.data.FlowDataModule` wraps the train and
validation loaders for Lightning.

## Training

{class}`~sckitflow.training.TrainingPlan` is a Lightning module. Each training step calls
{meth}`~sckitflow.core.methods.CFMTraining.compute_loss` on one `StepData` with a seeded
{class}`torch.Generator`, so every random draw is reproducible. The optimizer, devices, checkpoints and logging
belong to a `lightning.Trainer`.

```python
dmod = FlowDataModule(model.manager, model.dims, adata, n_train_steps=2_000, batch_size=128)
plan = TrainingPlan(model.training_method, torch.optim.Adam(model.module.parameters()))
lightning.Trainer(max_steps=2_000).fit(plan, datamodule=dmod)
```

With an inference method and metrics, the plan also scores validation sets, for example with
{class}`~sckitflow.core.metrics.EnergyDistance`.

## Prediction

{func}`~sckitflow.training.predict_adata` reads every group with {class}`~sckitflow.data.EvalLoader`, calls
{meth}`~sckitflow.core.methods.ODEInference.predict` on it and assembles the results into one
{class}`~anndata.AnnData`, with the group's `.obs` columns restored.

```python
pred = predict_adata(model.manager, model.dims, model.inference_method, adata)
```
