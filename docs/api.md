# API

## `sckitflow`

```{eval-rst}
.. module:: sckitflow
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    Model
    ModelConfig
```

## `sckitflow.data`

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

## `sckitflow.dataset`

```{eval-rst}
.. module:: sckitflow.dataset
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    dataset.toy_data.get_toy_dataset
    dataset.sim.get_dummy_adata
```

## `sckitflow.training`

```{eval-rst}
.. module:: sckitflow.training
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    training.TrainingPlan
    training.ValidationOutput
    training.predict_adata
```

## `sckitflow.core.methods`

```{eval-rst}
.. module:: sckitflow.core.methods
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.methods.FlowConfig
    core.methods.Flow
    core.methods.FlowInputs
    core.methods.CFMTrainingConfig
    core.methods.CFMTraining
    core.methods.MatchedTrainingConfig
    core.methods.MatchedTrainingMethod
    core.methods.ODEInferenceConfig
    core.methods.ODEInference
    core.methods.TrainingMethodConfig
    core.methods.InferenceMethodConfig
    core.methods.AbstractMethod
    core.methods.AbstractFlowMethod
    core.methods.SupportsTraining
    core.methods.SupportsInference
    core.methods.BaseMatcher
    core.methods.Matcher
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

## `sckitflow.core.nn`

### `sckitflow.core.nn.fields`

```{eval-rst}
.. module:: sckitflow.core.nn
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.nn.fields.NeuralVelocityConfig
    core.nn.fields.NeuralVelocity
    core.nn.fields.BaseNeuralFieldConfig
    core.nn.fields.NeuralFieldMixin
```

### `sckitflow.core.nn.blocks`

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

#### Pooling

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

#### Conditioning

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

## `sckitflow.core.coupling`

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

## `sckitflow.core.probability_paths`

```{eval-rst}
.. module:: sckitflow.core.probability_paths
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.probability_paths.PathConfig
    core.probability_paths.ProbabilityPath
    core.probability_paths.AffinePathConfig
    core.probability_paths.AffinePath
    core.probability_paths.EncDecPathConfig
    core.probability_paths.EncDecPath
    core.probability_paths.GaussianBridgePathConfig
    core.probability_paths.GaussianBridgePath
    core.probability_paths.InterpolantConfig
    core.probability_paths.Interpolant
    core.probability_paths.LinearInterpolantConfig
    core.probability_paths.LinearInterpolant
    core.probability_paths.TrigInterpolantConfig
    core.probability_paths.TrigInterpolant
    core.probability_paths.PathNoiseConfig
    core.probability_paths.PathNoise
    core.probability_paths.BridgeNoiseConfig
    core.probability_paths.BridgeNoise
    core.probability_paths.ConstantNoiseConfig
    core.probability_paths.ConstantNoise
    core.probability_paths.StartConfig
    core.probability_paths.Start
    core.probability_paths.SourceStartConfig
    core.probability_paths.SourceStart
    core.probability_paths.NoiseStartConfig
    core.probability_paths.NoiseStart
```

## `sckitflow.core.solvers`

```{eval-rst}
.. module:: sckitflow.core.solvers
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.solvers.BaseSolver
    core.solvers.ODESolver
    core.solvers.SDESolver
```

## `sckitflow.core.metrics`

```{eval-rst}
.. module:: sckitflow.core.metrics
.. currentmodule:: sckitflow

.. autosummary::
    :toctree: generated

    core.metrics.EnergyDistance
    core.metrics.MaximumMeanDiscrepancy
    core.metrics.rbf_kernel_torch
```

## `sckitflow.core.surrogate`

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
