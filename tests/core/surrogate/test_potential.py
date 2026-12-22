"""``SurrogatePotential`` against stand-ins for a trained method and its context data, no AnnData or Lightning."""

from types import SimpleNamespace

import pytest
import torch
from tests.data.shared import data_dims

from sckitflow.core.methods import FlowConfig, IsotropicGaussianNoiseSamplerConfig, ODEInference, ODEInferenceConfig
from sckitflow.core.surrogate import SurrogatePotential


class Inferer:
    """Records every prediction request and answers with ``response(step_data, generator)``."""

    def __init__(self, response):
        self.module = torch.nn.Linear(1, 1)
        self.response = response
        self.calls = []

    def predict(self, step_data, *, generator):
        self.calls.append(step_data)
        return self.response(step_data, generator)


class Context:
    """Just enough of a ``FlowDataModule``: continuous condition dims and one loader of ``(StepData, leaf)``."""

    def __init__(self, leaves, dims):
        self.data_dims = SimpleNamespace(condition_continuous_dims=dims)
        self.leaves = leaves
        self.dtype = None
        self.reads = 0

    @property
    def dm(self):
        return self

    def get_eval_loader(self, adata, **kwargs):
        self.reads += 1
        return self.leaves


def project(d):
    """A fixed projection of the conditions plus generator noise, so outputs depend on both."""
    weight = torch.randn(6, d, generator=torch.Generator().manual_seed(1234))

    def response(step_data, generator):
        flat = torch.cat(list(step_data["target_condition_data"].values()), -1)
        return flat @ weight[: flat.shape[-1]] + 0.1 * torch.randn(*flat.shape[:-1], d, generator=generator)

    return response


def mse(y, ystar):
    return ((y - ystar) ** 2).mean(-1)


def make(leaves=None, *, keys=("a",), n=4, ystar=None, response=None, **kwargs):
    ystar = torch.zeros(3) if ystar is None else ystar
    dims = kwargs.pop("dims", dict.fromkeys(keys, 3))
    if leaves is None:
        leaves = [({"target_condition_data": {k: torch.zeros(n, 3) for k in keys}}, f"leaf{i}") for i in range(3)]
    return SurrogatePotential(
        inferer=Inferer(response or project(len(ystar))),
        ystar=ystar,
        datamodule=Context(leaves, dims),
        adata=None,
        **{"readout": lambda pred: pred, "potential": mse, **kwargs},
    )


def conds(n=4, keys=("a",), **kwargs):
    return {k: torch.randn(n, 3, **kwargs) for k in keys}


def test_init():
    potential = make(ystar=torch.zeros(3, 1), mask=torch.tensor([1, 0, 1], dtype=torch.uint8), seed=42)
    assert potential.ystar.shape == (3,) and potential.seed == 42
    assert potential.mask.dtype == torch.bool and potential.mask.tolist() == [True, False, True]
    assert len(list(potential.buffers())) == 2 and not list(potential.parameters())
    assert make().mask.all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"ystar": torch.zeros(2, 3)}, "Invalid shape for target response"),
        ({"mask": torch.tensor([0, 2, 4])}, "boolean mask"),
        ({"mask": torch.ones(2, dtype=torch.bool)}, "same shape"),
    ],
)
def test_init_rejects(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make(**kwargs)


@pytest.mark.parametrize(("keys", "n"), [(("a",), 1), (("a",), 4), (("a", "b"), 3)])
def test_forward_is_differentiable_and_pure(keys, n):
    potential = make(keys=keys, n=n)
    c = conds(n, keys, requires_grad=True)
    before = {k: v.detach().clone() for k, v in c.items()}
    out = potential(c)
    assert out.shape == (n,)
    out.sum().backward()
    assert all(v.grad.shape == v.shape and torch.equal(v, before[k]) for k, v in c.items())
    with torch.no_grad():
        assert not potential(c).requires_grad


def test_context_is_read_once_and_every_leaf_predicted():
    potential = make()
    potential(conds())
    potential(conds())
    assert potential.datamodule.reads == 1 and len(potential.inferer.calls) == 6
    assert all(
        torch.equal(step["target_condition_data"]["a"], torch.zeros(4, 3)) for step, _ in potential.datamodule.leaves
    )


@pytest.mark.parametrize(("seed", "other", "same"), [(7, 7, True), (1, 2, False)])
def test_seed(seed, other, same):
    c = conds()
    assert torch.allclose(make(seed=seed)(c), make(seed=other)(c)) == same


def test_populations():
    potential, c = make(), conds()
    pops = potential.population_potentials(c, n_populations=3)
    assert pops.shape == (3, 4) and not torch.allclose(pops[0], pops[1])
    torch.testing.assert_close(pops[0], potential(c))


@pytest.mark.parametrize(
    "mask", [None, torch.tensor([True, False, True, False]), torch.tensor([1, 0, 1, 0], dtype=torch.uint8)]
)
def test_mask_narrows_response_and_target(mask):
    seen = {}

    def record(y, ystar):
        seen.update(y=y, ystar=ystar)
        return (y - ystar).sum(-1)

    ystar = torch.arange(4.0)
    make(ystar=ystar, response=lambda step, g: torch.ones(4, 4), potential=record, mask=mask)(conds())
    keep = slice(None) if mask is None else mask.bool()
    torch.testing.assert_close(seen["ystar"], ystar[keep])
    torch.testing.assert_close(seen["y"], torch.ones(4, 4)[:, keep])


@pytest.mark.parametrize(
    ("kwargs", "c", "match"),
    [
        ({}, {}, "empty condition dictionary"),
        ({"keys": ("a", "b")}, {"a": torch.zeros(4, 3), "b": torch.zeros(3, 3)}, "wrong number of optimization"),
        ({}, {"a": torch.zeros(4, 7)}, "Shape mismatch"),
        ({}, {"a": torch.zeros(4)}, "two-dimensional"),
        ({}, {"b": torch.zeros(4, 3)}, "does not appear in the reference"),
        ({"dims": None}, {"a": torch.zeros(4, 3)}, "do not include continuous"),
        ({}, {"a": torch.zeros(4, 3, device="meta")}, "not on the inference module's device"),
        ({"leaves": []}, {"a": torch.zeros(4, 3)}, "no prediction leaves"),
        ({"potential": lambda y, ystar: torch.zeros(1)}, {"a": torch.zeros(4, 3)}, "wrong shape"),
        ({"readout": lambda pred: torch.zeros(4, 10)}, {"a": torch.zeros(4, 3)}, "last dim"),
        (
            {"leaves": [({"target_condition_data": {"x": torch.zeros(2, 1), "y": torch.zeros(3, 1)}}, "leaf")]},
            {"a": torch.zeros(4, 3)},
            "disagree on their rows",
        ),
    ],
)
def test_forward_rejects(kwargs, c, match):
    with pytest.raises(ValueError, match=match):
        make(**kwargs)(c)


@pytest.mark.parametrize(
    ("source", "other", "expected"),
    [
        (None, None, (None, (3, 3), None)),
        (torch.randn(2, 4), None, ((2, 3, 4), (2, 3, 3), 2)),
        (None, torch.zeros(2, 1), (None, (2, 3, 3), 2)),
        (torch.randn(2, 4), torch.zeros(5, 1), ((10, 3, 4), (10, 3, 3), 10)),
    ],
)
def test_leaves_pair_with_the_conditions(source, other, expected):
    step = {
        "source_state": source,
        "target_state": torch.randn(7, 4),
        "target_condition_data": {} if other is None else {"other": other},
        "target_group_data": {"g": torch.ones(1, 2)},
        "extra": "kept",
    }
    potential = make([(step, "leaf")], response=lambda step, g: torch.zeros(3, 3))
    potential(conds(3))
    seen = potential.inferer.calls[0]
    source_shape = None if seen["source_state"] is None else tuple(seen["source_state"].shape)
    assert (source_shape, tuple(seen["target_condition_data"]["a"].shape), seen.get("n_pairs")) == expected
    assert seen["target_state"] is None and seen["extra"] == "kept" and seen["target_group_data"]["g"].shape == (1, 2)


def test_pairs_cover_every_source_and_condition_row():
    step = {
        "source_state": torch.tensor([[0.0], [1.0]]),
        "target_condition_data": {"x": torch.tensor([[10.0], [11.0]])},
    }
    potential = make([(step, "leaf")], response=lambda step, g: torch.zeros(3, 3))
    potential(conds(3))
    seen = potential.inferer.calls[0]
    pairs = zip(
        seen["source_state"][:, 0, 0].tolist(), seen["target_condition_data"]["x"][:, 0, 0].tolist(), strict=True
    )
    assert sorted(pairs) == [(0, 10), (0, 11), (1, 10), (1, 11)]


def test_ode_inference_gives_unsourced_pairs_a_pair_axis():
    field = torch.nn.Linear(1, 1)
    field.get_vf_fn = lambda *, condition_dict: lambda t, x: torch.zeros_like(x)
    flow = FlowConfig(initial=IsotropicGaussianNoiseSamplerConfig()).build()
    step = {"source_state": None, "target_condition_data": {"x": torch.zeros(2, 1)}}
    potential = SurrogatePotential(
        inferer=ODEInference(field, ODEInferenceConfig(n_steps=2), dims=data_dims(), flow=flow),
        ystar=torch.zeros(4),
        datamodule=Context([(step, "leaf")], {"a": 3}),
        adata=None,
        readout=lambda pred: pred.raw_samples.mean(0),
        potential=mse,
    )
    assert potential(conds(5)).shape == (5,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_buffers_move_with_the_module():
    potential = make().to("cuda")
    assert potential.mask.is_cuda and potential.ystar.is_cuda
