# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Added

- `GaussianBridgePathConfig(sigma=..., sigma_min=0.01)` (`sckitflow.path.gaussian_bridge`): a fixed path that always starts from standard normal noise. With that noise independent of the target, it has the law of the noisy Brownian bridge with one Gaussian draw; noise paired with the target by matched training breaks that. It cannot start from a source cell. Set `sigma_min=0` for the exact target.
- `Model.predict` generates individual draws from input cells and requested conditions, with optional velocity guidance for inverse problems. It runs on the model's device.
- `ODEInference.predict` takes `n_samples`, `n_obs` and `velocity_transform` per call.
- `DataManager.get_condition_tables` returns the `.uns` encoding tables the conditions read.
- `TrainingPlan.validation_step` returns a `ValidationOutput` for callbacks whenever it scores metrics.

- `DataManager` exposes each side's group and partition columns. Set `source_in_memory=False` to stream sources with an independent `source_chunk_size`.

- Conditions per observation on either side: `TargetConditionConfig` and `SourceConditionConfig` take arrays or `.obs` columns (encoded per row), so a source cell's own properties, e.g. the instrument settings it was measured at, condition the flow
- `NeuralFieldMixin.encode_condition(condition_dict)`: the condition encoder's embedding alone, without the source encoder, for CellFlow's `get_condition_embedding`; `None` for a field without a condition encoder
- `Loader(return_index=True)` (also a `LoaderKwargs` option) adds `target_row` and `source_row` to each batch, where each row sits in its AnnData, and with several AnnData `target_dataset` and `source_dataset`, which one by its position in the list passed. They stay aligned through coupling permutations
- `DataManager.get_required_fields()`: the `anndata.acc` references the schema reads, its `uns` tables as `A.uns[k]`, so a caller can open only those parts of a file with `boundannbatch.open_adata(path, *refs)`
- `AdaLNZeroConditioning` (`sckitflow.nn.conditioning.adaln_zero`): adaLN-Zero as in DiT, the state layer-normed without a learned affine and modulated by `(1 + gamma)`, `beta` projected from the SiLU of time and condition, the projection starting at zero as in FiLM
- `predict_adata` names the source cell behind each prediction in `obs["source_obs_name"]` when the batch has a source (one name per row, aligned as the source state is, repeated per sample under `aggregate="samples"`); `EvalLoader.source_obs_names` holds them per group
- `predict_adata(batch_size=...)` caps the observations per `predict` call, splitting a larger group into batches whose predictions are concatenated back (replaces `chunk_size`; `progress_total` is removed, the bar counts groups again without reading the data twice). A split batch keeps its group's encoding and has its own `n_obs`, so predicting from noise without a source no longer fails. Requires scfit 0.0.12
- Layers can be reps: the state (`target_sample_rep`, `source_sample_rep`), the coupling reps and the continuous covariates may each be `A.layers[k]`
- `EnergyDistance(max_samples=...)` and `MaximumMeanDiscrepancy(max_samples=...)` score a fixed random subset of at most that many rows per update: validation scores every sample, and the cost is quadratic in the rows

### Changed

- Unconditional ODE prediction and validation count standalone draws per group across batches. Those draws have no corresponding input row and omit row-specific responses.
- **Breaking**. Set `ModelConfig.flow = FlowConfig(source_role=..., path=...)`, both required: `"start"` transports each source cell, `"condition"` generates from noise with the field conditioned on the source (GENOT), and `"none"` generates from noise. The path's start is checked against the role: `SourceStartConfig` for `"start"`, `NoiseStartConfig` for the other two. Training and prediction share the built path's start, so method configs no longer accept `probability_path`. Custom method builders receive `flow`.
- `MatchedTrainingConfig` without source cells (`source_role="none"`, no `data.source`) draws the start first and pairs it with the target on the state, as in OT-CFM from noise (Tong et al. 2023) and multisample flow matching (Pooladian et al. 2023). It used to raise without `rep_lin` and, with it, leave the batch unpaired. Couplings across spaces and a `method` other than `CFMTrainingConfig` are rejected there. `DataDimensions.has_source` records whether the data selects source cells.
- **Breaking**. `time_sampler` moves to `CFMTrainingConfig` alone and defaults to `UniformTimeSamplerConfig()` instead of `None`. `ODEInferenceConfig` no longer accepts it.
- **Breaking**. `ODEInference.predict` raises when `n_obs` does not match the source or paired rows.
- `mean_samples` returns `X` for a prediction without `raw_samples`.
- **Breaking**. `FlowMethodConfig` is removed, and `CFMTraining` and its config's `build` take a built `flow=`, while `ODEInference` and its config's `build` take `initial_distribution=`, which `ModelConfig` fills with the flow's `path.initial_distribution`. A field's `source_encoder` is required with `source_role="condition"`, allowed with `"start"` and `SourceStartConfig(sigma > 0)`, and rejected otherwise.
- **Breaking**. Prediction refuses inputs a model would ignore. `Model.predict(adata)` raises for a noise flow that never reads the cells, such as a field without a condition encoder. `predict_adata(..., source={})` raises for a transport model instead of predicting without sources.

- Sinkhorn and unbalanced Sinkhorn couplings run a fused log-domain loop in torch (`torch.compile`), 55-220x faster than POT's `sinkhorn_log` on a GPU batch of 8192 cells, with the same plan. `stop_thr` is now the mean relative marginal error, `None` meaning 1e-3: POT's float32 default `1e-9` was never reached, so every solve ran to `num_iter_max`.
- Breaking change to `DataManagerConfig` and prediction. Replace `control` with `source`, and `group_by` with `source_group_by` and `target_group_by`. Use a shared comparison column in `match_on` for explicit mappings previously supplied through `pairs`. Group conditions use `empty_value` to omit inactive slots. Selector and `empty_value` values are read as the column's dtype, so a spec's `"0"` matches a numeric column. Update saved specs before reloading.
- `predict_adata` moves each batch to the module's device; batches used to stay where the loader built them.
- `split_by` now applies to both sides. The labels `all` (rows every split uses) and `train` (the split trained on) are reserved. Pass `split` to `get_eval_loader` or `predict_adata` to select a split.
- Breaking: requires Python 3.13, anndata 0.14 and boundannbatch 0.3
- A rep inside an AnnData held in `.uns` (`A.uns[k].AD.obsm[...]`) is refused
- The entropic linear couplings solve in the log domain, so a small `reg` such as 0.01 no longer underflows to a degenerate plan on float32: `sinkhorn` and `partial` through POT's `method="sinkhorn_log"` (requires POT 0.9.7), `unbalanced` through sckitflow's own log-domain form of POT's `sinkhorn_knopp_unbalanced`, as POT has none
- The Gromov-Wasserstein couplings (`gromov_wasserstein`, `fused_gromov_wasserstein`) solve their inner Sinkhorn steps in the log domain, so a small `epsilon` such as 0.1 no longer underflows on float32 to a plan that has lost its marginals (POT's warning "Solver failed to produce a transport plan"), which `_sanitize_coupling_matrix` does not catch. POT hard-codes plain Sinkhorn-Knopp there, so sckitflow runs POT's projected-gradient loop itself
- `sckitflow.trainer` is renamed `sckitflow.training`
- Breaking: the top level holds only `Model`, `ModelConfig` and `predict_adata`. The sampler configs move to `sckitflow.core.methods`, the simulated data (`get_dummy_adata`) to `sckitflow.dataset.sim`, and `get_logger` leaves the public API
- `Model` is a frozen dataclass rather than a `NamedTuple`, so it no longer unpacks or indexes
- The group encoder configs are exported from `sckitflow.data`
- `predict_adata` moves to `sckitflow.training` and takes `(manager, dims, inference_method, adata)` in place of a datamodule, so a built or loaded model predicts with `predict_adata(model.manager, model.dims, model.inference_method, adata)` and needs no `FlowDataModule`; batches are built in the module's dtype
- Breaking: every type id is namespaced as `sckitflow.<id>` (`nn.mlp` is `sckitflow.nn.mlp`, `model` is `sckitflow.model`), and sckitflow registers the `modelbinder.components` entry point so `PretrainedConfig.load_folder` finds its components without importing sckitflow first. `import sckitflow` now also registers the `surrogate` configs. Specs and models saved with the bare ids do not load. Every spec now carries its `version`, as modelbinder requires: a hand-written config gives `version: 1` next to each `type`, as `docs/configs/cellflow.yaml` does
- `Model.from_pretrained` reads the spec with `ModelConfig.load_folder(path)` and `Model.save_pretrained` writes with `ModelConfig.save_folder`, modelbinder's building blocks. A folder holding another spec now raises pydantic's `ValidationError` instead of `TypeError`. sckitflow's configs subclass modelbinder's `ComponentConfig`, formerly `Component`, and `ModelConfig` subclasses its `PretrainedConfig`
- A saved model's `README.md` names sckitflow as its library and says to load it with `Model.from_pretrained`
- Breaking: the array fields of `DataManagerConfig` (`target_sample_rep`, `source_sample_rep`, `rep_lin`, `source_rep_quad`, `target_rep_quad`, `continuous_conditions`, `target_continuous_covs`) take `anndata.acc` references, written in configs as `"X"`, `"layers.<k>"` or `"obsm.<k>"`. Bare names like `X_pca` are rejected
- Breaking: nothing defaults to `.X`: `target_sample_rep` is required, `DataManager()` without a config is removed, and a linear coupling term is read only when `rep_lin` is set. A matched method missing its coupling rep raises at build
- Breaking for Python callers: the loaders (`Loader`, `EvalLoader`) and the schemas (`StateDataSchema`, `CouplingDataSchema`, `ConditionDataSchema`, `ResponseDataSchema`) take references instead of `obsm` keys, `target_sample_rep` is required by the loaders, and `sckitflow.data._loader.get_rep` and `_get_loc` are removed (`adata[ref]` and `ref.isin(adata)` replace them)
- Breaking: `use_linear` is removed; leave `rep_lin` unset for pure Gromov-Wasserstein. One rep may serve several coupling terms
- scfit is replaced by its two successors: `modelbinder>=0.4.0` (the component registry, `save_folder` / `load_folder`) and `boundannbatch>=0.3` (the streaming data layer, with the `anndata.acc` reference API). The `cupy-cuda12` / `cupy-cuda13` extras install boundannbatch's
- The velocity field is rebuilt from nested configs: `MLPVelocity` / `MLPVelocityConfig` (`velocity_field.mlp`) are replaced by `NeuralVelocity` / `NeuralVelocityConfig` (`sckitflow.nn.models.velocity`), whose `state_encoder`, `time_features`, `time_encoder`, `condition_encoder`, `source_encoder`, `conditioning` and `field_decoder` are configs of their own instead of flat `*_kwargs` and `*_id` arguments. The blocks move to `sckitflow.core.nn.blocks` and `sckitflow.core.nn.composite` with `sckitflow.nn.*` type ids (`mlp` is `sckitflow.nn.mlp`), and `Resnet1d`, `BaseVelocityField`, `get_time_features_fn`, `make_custom_time_features`, `ott_jax_time_features` and `torch_cfm_time_features` are removed. Specs and models saved before do not load; `docs/configs/cellflow.yaml` shows the new form
- `SetEncoder` is built from a `SetEncoderConfig` and the per-covariate input widths (`categorical_dims`, `continuous_dims`), which come from the data
- `FiLMConditioning`: `gamma` and `beta` are a linear map of the SiLU of time and condition, no longer passed through a SiLU themselves (that bounded both below about -0.28), and the state becomes `(1 + gamma) * x + beta`, so `gamma` is an offset from 1 as in the FiLM paper. The projection starts at zero, as DiT's, so the layer starts as the identity
- The `gpu` extra is replaced by `cupy-cuda12` and `cupy-cuda13` (scfit's extras of the same name, cupy with its CUDA toolkit wheels). The uv selectors pair torch and cupy by CUDA major: `cu126` takes torch from the cu126 index with `cupy-cuda12`, `cu130` with `cupy-cuda13`. Requires scfit 0.0.13
- Matching reports `coupling_fallback` with the training loss: 1 when the plan was non-finite or all zero and the batch was matched at random (this replaces the warning, which needed a host sync every step). The loss metric is a tensor, so neither is read back per step; plan sampling draws by inverse CDF, as ott-jax's `sample_joint`, with no limit on the plan's size
- Matching stays in torch on the batch's device: the couplings pass torch tensors to POT, sample pairs by inverse CDF over the plan and return index tensors (and a torch plan with `return_matrix=True`), without syncing with the host in sckitflow's own code; a non-finite or all-zero plan falls back to random pairs silently, as warning would need that sync. They draw from the step's `torch.Generator`, so the `rng` argument of the couplings, `Matcher.match` and `compute_loss` is replaced by `generator` or removed, and `generators` returns only the torch generator. The (fused) Gromov-Wasserstein configs take `inner_num_iter_max` and `inner_stop_thr` for POT's inner Sinkhorn solves: its default `stopThr=1e-9` is never reached in float32, and `1e-4` cut a fused GW solve on a 256 x 256 batch on an A100 from 36.5 s to 0.5 s
- `DataManager.get_data_dimensionalities` sizes each representation from its shape in the files whose cells read it, and the condition and group encodings by encoding one group the way the loaders do, so the dimensions and the batches come from one code path. The in-memory containers that only fed the dimensions (`DistributionData`, `StateData`, `MixedTypeData`, `CouplingData`), `DataManager.get_distribution_data` and the schemas' `get_data` are removed
- `DataManagerConfig.condition_state_key` and `target_categorical_covs_dict` are removed: only the dimensions honoured them, never the loaders, so a model sized with them trained on differently shaped batches

- `DataManagerConfig.sample_rep` is renamed `target_sample_rep`, next to the new `source_sample_rep`; the loaders' `sample_rep` argument likewise
- The torch stack (`torch`, `lightning`, `pot`, `torchdiffeq`, `torchmetrics`, `torchsde`) is a core dependency: `import sckitflow` always needed it. The `torch` extra is removed. `cloudpickle` moves to the test extra, and the unused `sckitflow._runtime` is removed

- `RunConfig` / `Run` / `save_run` / `load_run` are replaced by `ModelConfig` / `Model` (the data schema, module, training and inference methods) with `Model.save_pretrained` / `Model.from_pretrained` in the Hugging Face Hub layout of `scfit.pretrained` (`config.json` plus `module/model.safetensors`); `from_pretrained` also takes a Hub repo id. How a training run goes (optimizer, seeds, batch size, steps) is the experiment's: `FlowDataModuleConfig` and `OptimizerConfig` are removed. A model reads back under the package versions that saved it
- `FlowDataModule` holds its `adata` for its whole life: `attach`, `set_predict_data`, `predict_dataloader` and its `control_adata` are removed. `load_from_checkpoint(path, adata)` builds it with the data, and `predict_adata` builds its eval loader per call.
- Every `AnnData` argument of the data stack (`DataManager`, `FlowDataModule`, the loaders, `predict_adata`) also takes a list of them, read as one dataset; they must agree on dims and feature names, and the `.uns` tables the schema reads are merged across them (an entry in several must match). Requires scfit 0.0.11
- The split is no longer part of a run: `RunConfig.splitter` / `splitter_seed` and `DataManager(splitter=...)` are removed. Write the split column beforehand and declare it with `split_by`.
- `control_adata` is removed everywhere (`DataManager.get_dataloaders` / `get_eval_loader`, the loaders, `predict_adata`). Controls are drawn from the streamed data by the schema, and the loader holds just them in memory.
- `predict_adata` returns every sample by default: with `n_samples` > 1 there is one row per (input row, sample), its obs repeated and the sample's index in `obs["sample_idx"]`. `aggregate="mean"` gives the old output, the mean over samples in `.X` and every sample in `obsm["raw_samples"]`
- Probability paths are rebuilt after Meta's `flow_matching`. `AffinePath(interpolant, noise=None, *, start)` samples `x_t = alpha_t x0 + beta_t x1 + sigma_t eps` and its velocity: an `Interpolant` gives `alpha_t` and `beta_t`, an optional `PathNoise` gives `sigma_t`, and without noise nothing is drawn. `EncDecPath(sigma, *, start)` is a fixed path that collapses `x0` into noise and expands it towards `x1`. Paths are configured as a family, `PathConfig`: `AffinePathConfig` (`sckitflow.path.affine`) and `EncDecPathConfig` (`sckitflow.path.enc_dec`). The interpolants are `LinearInterpolantConfig` (`sckitflow.interpolant.linear`) and `TrigInterpolantConfig` (`sckitflow.interpolant.trig`); the noise is `BridgeNoiseConfig` (`sckitflow.path_noise.bridge`), `sigma * sqrt(t(1 - t))`, or `ConstantNoiseConfig` (`sckitflow.path_noise.constant`), `sigma`.
- **Breaking**. Every path holds its required `start`, the distribution of `x0`: `SourceStartConfig(sigma=None)` (`sckitflow.start.source`) starts at the source cell `S`, or at `S + sigma z` with `sigma > 0`, and `NoiseStartConfig(sampler=...)` (`sckitflow.start.noise`) from noise. Flow methods draw `x0` from their path's start, so `FlowMethodConfig.probability_path` is required and `generate_from_noise` and `noise_sampler` are removed; `CFMTraining` and `ODEInference` take their config. `ODEInference` starts from `path.initial_distribution`, the path at `t = 0`: its start, or with `ConstantNoiseConfig(sigma)` the start plus `sigma * eps`, as in Tong et al. 2023 (Prop. 3.3).
- **Breaking**. `ProbabilityPathConfig`, `BaseProbabilityPath`, `LinearDiracProbabilityPath`, `LinearGaussianProbabilityPath`, `SchrodingerBridgeProbabilityPath`, `VariancePreservingDiracProbabilityPath`, their configs, ids and `sampler_cfg` are removed; specs saved with them do not load. With a `start`:
  - `LinearDiracProbabilityPath` is `AffinePathConfig()`
  - `LinearGaussianProbabilityPath` is `AffinePathConfig(noise=ConstantNoiseConfig(sigma=...))`
  - `SchrodingerBridgeProbabilityPath` is `AffinePathConfig(noise=BridgeNoiseConfig(sigma=...))`
  - `VariancePreservingDiracProbabilityPath` is `AffinePathConfig(interpolant=TrigInterpolantConfig())`

### Removed

- `sckitflow.preprocessing`, `sckitflow.external`, `sckitflow.data.splitters`, `docs/scripts/fit_cfm.py` and the `scripts` extra. Splitting, PCA and the training script live in [flowrun](https://github.com/selmanozleyen/flowrun) now

### Added

- `DataManagerConfig.source_sample_rep`: the sources may have their own state rep (e.g. ATAC controls flowing into RNA targets), of any width (`DataDimensions.source_state_dim`). The velocity field reads it through its source encoder, which is then required, and a flow with `source_role="start"` refuses it; generating from noise conditioned on the encoded source, as GENOT does, learns the map
- A dataset split across files only needs each representation where the cells reading it are: the loaders route the files holding targets and those holding sources to separate scfit sources, so e.g. `source_rep_quad` can live only in the controls' file. A file missing a representation its cells need raises an error naming the file, the side and the schema field
- `sckitflow.core.surrogate.SurrogatePotential`: a differentiable potential of continuous condition covariates through a trained inference method, averaged over the groups of its context data (`adata`), which it reads once per device onto the inference module's device. It takes a `readout` and a `potential`; `MeanSamplesReadoutConfig` and `SquaredErrorPotentialConfig` build the common ones
- Basic tool, preprocessing and plotting functions
- `RunConfig.build` and `load_run` take `control_adata`, and `RunConfig.build` takes `metrics`


### Changed

- Flow method configs take only configs: live probability paths and raw sampler callables are rejected
- Time and noise samplers are separate families (`TimeSamplerConfig`, `NoiseSamplerConfig`)

### Fixed

- `MLP` no longer normalizes or drops out its output layer. With `use_layernorm` (no affine) every output row had mean 0 and variance 1, so a velocity decoder could not express a drift: a flow from noise to data away from zero (e.g. logicle-scale cytometry) stayed at the noise. Saved models with `use_layernorm`, `use_batchnorm` or dropout in an MLP load as before but predict differently
- Gromov-Wasserstein and fused Gromov-Wasserstein couplings default to `scale_cost="mean"`, like the linear ones: unscaled float32 costs made entropic GW underflow to an all-zero plan. A batch whose plan is all zero still falls back to random pairs; the training plan warns once per epoch with how many batches did
- Pure Gromov-Wasserstein matching (`use_linear=False`) no longer fails on the missing linear term ([#145](https://github.com/theislab/sckitflow/issues/145))
- OT couplings sample matched pairs from the plan with replacement. Drawing without replacement pulled pair frequencies toward uniform (off-diagonal pairs of `[[.45, .05], [.05, .45]]` came out ~35% too often)
- `TrainingPlan` keys its training generators by rank, optimizer step and batch index: with `accumulate_grad_batches > 1` every micro-batch of a step drew the same time, noise and matching randomness, and every DDP rank drew the same noise. `predict_adata` now keys its generators like `TrainingPlan.predict_step`, so both give the same predictions for a seed
- With `n_samples` > 1, validation scored the mean over each row's samples, a distribution with 1 / `n_samples` of the predicted variance. It now scores every sample
