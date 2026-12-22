# API

The public classes, grouped like the concept pages. Each section links to the page that explains it.

## Model

A spec and the model built from it. See {doc}`training`.

```{eval-rst}
.. module:: sckitflow
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    Model
    ModelConfig
```

## Data

The schema, the loaders and the conditions. See {doc}`data_format`.

```{eval-rst}
.. module:: sckitflow.data
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    data.DataManagerConfig
    data.DataManager
    data.FlowDataModule
    data.DataDimensions
    data.Loader
    data.EvalLoader
    data.LoaderKwargs
```

### Conditions

```{eval-rst}
.. autosummary::
    :toctree: generated

    data.conditions.GroupConditionConfig
    data.conditions.SourceConditionConfig
    data.conditions.TargetConditionConfig
```

### Group encoders

```{eval-rst}
.. autosummary::
    :toctree: generated

    data.GroupEncoderConfig
    data.LabelEncoderConfig
    data.OneHotEncoderConfig
    data.IdentityTransformerConfig
    data.Log1pTransformerConfig
    data.AffineTransformerConfig
```

## Training and prediction

The Lightning module and the prediction entry point. See {doc}`training`.

```{eval-rst}
.. module:: sckitflow.training
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    training.TrainingPlan
    training.predict_adata
```

## Flow matching

The training and inference methods and the flow settings they share. See {doc}`flow_matching`.

```{eval-rst}
.. module:: sckitflow.core.methods
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.methods.FlowMethodConfig
    core.methods.CFMTrainingConfig
    core.methods.CFMTraining
    core.methods.ODEInferenceConfig
    core.methods.ODEInference
    core.methods.AbstractFlowMethod
    core.methods.AbstractMethod
```

### Probability paths

```{eval-rst}
.. module:: sckitflow.core.probability_paths
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.probability_paths.PathConfig
    core.probability_paths.LinearPathConfig
    core.probability_paths.TrigPathConfig
    core.probability_paths.EncDecPathConfig
    core.probability_paths.BasePath
    core.probability_paths.LinearPath
    core.probability_paths.TrigPath
    core.probability_paths.EncDecPath
```

### Samplers

```{eval-rst}
.. autosummary::
    :toctree: generated

    core.methods.SamplerConfig
    core.methods.TimeSamplerConfig
    core.methods.NoiseSamplerConfig
    core.methods.UniformTimeSamplerConfig
    core.methods.IsotropicGaussianNoiseSamplerConfig
```

## Couplings

How source and target cells are paired in a batch. See {doc}`flow_matching`, section Couplings.

```{eval-rst}
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.methods.MatchedTrainingConfig
    core.methods.MatchedTrainingMethod
    core.methods.BaseMatcher
    core.methods.Matcher
```

```{eval-rst}
.. module:: sckitflow.core.coupling
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.coupling.CouplingConfig
    core.coupling.IndependentCouplingConfig
    core.coupling.ExactCouplingConfig
    core.coupling.SinkhornCouplingConfig
    core.coupling.PartialCouplingConfig
    core.coupling.UnbalancedCouplingConfig
    core.coupling.GromovWassersteinCouplingConfig
    core.coupling.FusedGromovWassersteinCouplingConfig
    core.coupling.independent_coupling
    core.coupling.ot_linear_coupling
    core.coupling.ot_quadratic_coupling
```

## Velocity fields

The network $v_\theta$ and its building blocks. See {doc}`flow_matching`, section Conditions.

```{eval-rst}
.. module:: sckitflow.core.nn
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.nn.ModuleConfig
    core.nn.fields.NeuralVelocityConfig
    core.nn.fields.NeuralVelocity
    core.nn.fields.BaseNeuralFieldConfig
    core.nn.fields.NeuralFieldMixin
```

### Blocks

```{eval-rst}
.. autosummary::
    :toctree: generated

    core.nn.blocks.MLPConfig
    core.nn.blocks.MLP
    core.nn.blocks.MLPEncoderConfig
    core.nn.blocks.ResNetConfig
    core.nn.blocks.ResNet
    core.nn.blocks.SetEncoderConfig
    core.nn.blocks.SetEncoder
    core.nn.blocks.TorchCFMTimeFeaturesConfig
    core.nn.blocks.OTTJaxTimeFeaturesConfig
```

### Pooling

```{eval-rst}
.. autosummary::
    :toctree: generated

    core.nn.blocks.PoolingLayerConfig
    core.nn.blocks.BasePoolingLayer
    core.nn.blocks.MeanPoolingConfig
    core.nn.blocks.SumPoolingConfig
    core.nn.blocks.AttentionPoolingConfig
    core.nn.blocks.TokenAttentionPoolingConfig
    core.nn.blocks.TokenAttentionPooling
    core.nn.blocks.SeedAttentionPoolingConfig
    core.nn.blocks.SeedAttentionPooling
```

### Conditioning

```{eval-rst}
.. autosummary::
    :toctree: generated

    core.nn.blocks.BaseConditioningLayerConfig
    core.nn.blocks.BaseConditioningLayer
    core.nn.blocks.ConcatConditioningConfig
    core.nn.blocks.ConcatConditioning
    core.nn.blocks.FiLMConditioningConfig
    core.nn.blocks.FiLMConditioning
    core.nn.blocks.AdaLNZeroConditioningConfig
    core.nn.blocks.AdaLNZeroConditioning
    core.nn.blocks.ResNetConditioningConfig
    core.nn.blocks.ResNetConditioning
```

## Solvers

The integrators inference runs. See {doc}`flow_matching`, section Inference.

```{eval-rst}
.. module:: sckitflow.core.solvers
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.solvers.BaseSolver
    core.solvers.ODESolver
    core.solvers.SDESolver
```

## Extension contracts

What a training or inference method must provide. See {doc}`extending`.

```{eval-rst}
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.methods.SupportsTraining
    core.methods.SupportsInference
    core.methods.TrainingMethodConfig
    core.methods.InferenceMethodConfig
```

## Metrics

Distances between predicted and observed cells, for validation. See {doc}`training`.

```{eval-rst}
.. module:: sckitflow.core.metrics
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.metrics.EnergyDistance
    core.metrics.MaximumMeanDiscrepancy
    core.metrics.rbf_kernel_torch
```

## Surrogate potentials

A differentiable score of continuous conditions through a trained model, for optimizing them. See {doc}`notebooks/surrogate_example`.

```{eval-rst}
.. module:: sckitflow.core.surrogate
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.surrogate.SurrogatePotential
    core.surrogate.ReadoutConfig
    core.surrogate.MeanSamplesReadoutConfig
    core.surrogate.PotentialConfig
    core.surrogate.SquaredErrorPotentialConfig
    core.surrogate.mean_samples
    core.surrogate.squared_error
```

## Example data

Toy and simulated datasets for tutorials and tests.

```{eval-rst}
.. module:: sckitflow.dataset
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    dataset.toy_data.get_toy_dataset
    dataset.sim.get_dummy_adata
```
