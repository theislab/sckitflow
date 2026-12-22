# Extending sckitflow

Every part of a model is a config that builds a runtime object. You extend sckitflow by writing a new config
in an existing family. Once registered, it works in a {class}`~sckitflow.ModelConfig`, saves with
{meth}`~sckitflow.Model.save_pretrained` and loads back with {meth}`~sckitflow.Model.from_pretrained`.

## Extension points

| Extension | Subclass | Provide | The runtime object |
| --- | --- | --- | --- |
| [velocity field](#velocity-field) | {class}`~sckitflow.core.nn.ModuleConfig` | `build(dims)` | a {class}`torch.nn.Module` with `forward(t, x, *, condition_dict, source)` and `get_vf_fn` |
| [probability path](#probability-path) | {class}`~sckitflow.core.probability_paths.PathConfig` | `build()` | a {class}`~sckitflow.core.probability_paths.BasePath` |
| [time or noise sampler](#time-sampler) | {class}`~sckitflow.core.methods.TimeSamplerConfig`, {class}`~sckitflow.core.methods.NoiseSamplerConfig` | `fn` | `fn(shape, *, generator, device, dtype)` |
| [coupling](#coupling) | {class}`~sckitflow.core.coupling.CouplingConfig` | `fn` | `fn(*, source_lin, target_lin, source_quad, target_quad, generator)` returning index pairs |
| [group encoder](#group-encoder) | {class}`~sckitflow.data.GroupEncoderConfig` | `build(context)` | a fitted scikit-learn transformer |
| conditioning layer | {class}`~sckitflow.core.nn.blocks.BaseConditioningLayerConfig` | `layer` | a {class}`~sckitflow.core.nn.blocks.BaseConditioningLayer` |
| training method | {class}`~sckitflow.core.methods.TrainingMethodConfig` | `build(module, *, dims)` | a {class}`~sckitflow.core.methods.SupportsTraining` |
| [inference method or solver](#solver) | {class}`~sckitflow.core.methods.InferenceMethodConfig` | `build(module, *, dims)` | a {class}`~sckitflow.core.methods.SupportsInference` |

A training or inference method receives one `StepData` per batch. {doc}`training` lists its keys and shapes.
{doc}`flow_matching` says which term of the math each family implements.

## Registering a config

A config is a frozen pydantic model. `@component` registers it under a type id, the name its spec carries:

```python
from modelbinder.registry import component


@component("mylab.coupling.nearest_source")
class NearestSourceCouplingConfig(CouplingConfig): ...
```

- Name the id `"<package>.<kind>.<name>"`. The prefix must be your package.
- Declare your package as an entry point, so a saved spec loads before anything imports it:

  ```toml
  [project.entry-points."modelbinder.components"]
  mylab = "mylab"
  ```

- When you change the fields, bump `@component(..., version=2)` and override `migrate_spec` if old specs
  need converting.
- Defaults live on the config. Unknown fields fail validation, so a typo never passes silently.

Check the round trip in a test:

```python
assert ModelConfig.from_spec(spec.to_spec()) == spec
```

## Velocity field

The module receives the time, the state and the conditions, and returns a velocity of the state's shape.

| Argument | In training | In the ODE solver |
| --- | --- | --- |
| `t` | $(B,)$ | $()$ |
| `x` | $(B, D)$ | $(B, D)$, or $(n_\text{samples}, B, D)$ |
| `condition_dict` | `target_condition_data`, `source_condition_data` and `target_group_data` merged | the same |
| `source` | `source_state` | `source_state` |

`get_vf_fn` binds the conditions and returns `v(t, x)` for the solver. This field ignores the conditions:

```python
from functools import partial

import torch
from modelbinder.registry import component

from sckitflow.core.nn import ModuleConfig


class TinyVelocity(torch.nn.Module):
    def __init__(self, state_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(state_dim + 1, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, state_dim)
        )

    def forward(self, t, x, *, condition_dict=None, source=None):
        t = t.reshape(*t.shape, 1).expand(*x.shape[:-1], 1)
        return self.net(torch.cat([x, t], dim=-1))

    def get_vf_fn(self, condition_dict=None, source=None):
        return partial(self.forward, condition_dict=condition_dict, source=source)


@component("mylab.nn.tiny_velocity")
class TinyVelocityConfig(ModuleConfig):
    hidden: int = 64

    def build(self, dims):
        return TinyVelocity(dims.state_dim, self.hidden)
```

Use it in place of {class}`~sckitflow.core.nn.fields.NeuralVelocityConfig`:

```python
spec = ModelConfig(
    data=DataManagerConfig(target_sample_rep=A.X),
    module=TinyVelocityConfig(hidden=32),
    training=CFMTrainingConfig(),
    inference=ODEInferenceConfig(generate_from_noise=True, n_samples=100),
)
spec.to_spec()["module"]  # {'type': 'mylab.nn.tiny_velocity', 'version': 1, 'hidden': 32}
```

To read conditions, give the module a {class}`~sckitflow.core.nn.blocks.SetEncoder`, as
{class}`~sckitflow.core.nn.fields.NeuralVelocity` does. {doc}`notebooks/try_custom_ae` wraps a whole
autoencoder this way.

## Probability path

A path defines $\alpha_t$, $\beta_t$ and $\sigma_t$; {class}`~sckitflow.core.probability_paths.BasePath`
derives $x_t$ and $u_t$ from them. This one keeps the noise constant in time, as in I-CFM
{cite:p}`Tong_2024`:

```python
import torch
from modelbinder.registry import component

from sckitflow.core.probability_paths import BasePath, PathConfig


class ConstantNoisePath(BasePath):
    def compute_alpha_t(self, t):
        return 1 - t

    def compute_beta_t(self, t):
        return t

    def compute_sigma_t(self, t):
        return self.sigma * torch.ones_like(t)


@component("mylab.probability_path.constant_noise")
class ConstantNoisePathConfig(PathConfig):
    def build(self) -> ConstantNoisePath:
        return ConstantNoisePath(self.sigma, sampler_cfg=self.sampler_cfg)
```

```python
path = ConstantNoisePathConfig(sigma=0.1, sampler_cfg=IsotropicGaussianNoiseSamplerConfig())
CFMTrainingConfig(probability_path=path)
```

## Time sampler

A sampler config binds its fields to a function. The function draws from `generator` on the given device.
This one samples $t$ from a logit-normal, which puts more steps near $t = \tfrac12$:

```python
import torch
from modelbinder.registry import component

from sckitflow.core.methods import TimeSamplerConfig


def logit_normal(shape, *, generator, device=None, dtype=None, mean, std):
    z = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    return torch.sigmoid(mean + std * z)


@component("mylab.time_sampler.logit_normal")
class LogitNormalTimeSamplerConfig(TimeSamplerConfig):
    fn = logit_normal

    mean: float = 0.0
    std: float = 1.0
```

```python
CFMTrainingConfig(time_sampler=LogitNormalTimeSamplerConfig(std=0.5))
```

A noise sampler is the same, subclassing {class}`~sckitflow.core.methods.NoiseSamplerConfig`.

## Coupling

A coupling gets the batch's coupling reps and returns one source index and one target index per pair. The
reps are `rep_lin` and the quadratic reps; without any, it gets the states. Return `(None, None)` to leave the
batch unpaired. This one pairs every target with its nearest source:

```python
import torch
from modelbinder.registry import component

from sckitflow.core.coupling import CouplingConfig


def nearest_source(*, source_lin, target_lin, source_quad=None, target_quad=None, generator):
    src = torch.cdist(target_lin, source_lin).argmin(dim=1)
    return src, torch.arange(target_lin.shape[0], device=src.device)


@component("mylab.coupling.nearest_source")
class NearestSourceCouplingConfig(CouplingConfig):
    fn = nearest_source
```

```python
MatchedTrainingConfig(method=CFMTrainingConfig(), coupling=NearestSourceCouplingConfig())
```

{class}`~sckitflow.core.methods.Matcher` reindexes every per-cell field of the `StepData` by the returned
indices. A coupling that also takes `return_matrix` returns the plan third, and the matcher logs
`coupling_fallback` from it.

## Group encoder

A group encoder turns an `.obs` column into numbers for a condition. `build` returns a fitted scikit-learn
transformer. It must map a category the same way on any data, so put the vocabulary or the parameters on the
config, never learn them from `context.data`:

```python
import numpy as np
from modelbinder.registry import component
from sklearn.preprocessing import FunctionTransformer

from sckitflow.data import GroupEncoderConfig


def _log10(x, offset):
    return np.log10(x + offset)


def _exp10(y, offset):
    return 10**y - offset


@component("mylab.group_encoder.log10")
class Log10TransformerConfig(GroupEncoderConfig):
    offset: float = 1.0

    def build(self, context):
        kw = {"offset": self.offset}
        return FunctionTransformer(_log10, inverse_func=_exp10, kw_args=kw, inv_kw_args=kw).fit(context.data)
```

```python
GroupConditionConfig(columns=("dose",), encoding=Log10TransformerConfig())
```

## Solver

{class}`~sckitflow.core.methods.ODEInference` integrates with {func}`torchdiffeq.odeint`, so any torchdiffeq
method works without code:

```python
ODEInferenceConfig(n_steps=20, solver_kwargs={"method": "rk4"})
ODEInferenceConfig(solver_kwargs={"method": "dopri5", "rtol": 1e-5, "atol": 1e-5})
```

A new integrator, or a different way to predict, is an {class}`~sckitflow.core.methods.InferenceMethodConfig`.
Its `build(module, *, dims)` returns an object with `module`, `dims` and
`predict(step_data, *, generator) -> PredictionData`. {class}`~sckitflow.core.solvers.ODESolver` and
{class}`~sckitflow.core.solvers.SDESolver` are the building blocks; {class}`~sckitflow.core.methods.ODEInference`
shows how to draw the start point and expand the conditions.

## Checklist

- Draw every random number from the `generator` you are given.
- Allocate tensors on the input's device and dtype.
- Test the spec round trip and one training step on toy data.
