"""
Tests for nn.py (Week 2).   pytest -k step06 -v    then    pytest -k step07 -v
"""
import random

import pytest

from engine import Value
from nn import MLP, Layer, Neuron


def count(params):
    return len(list(params))


# ---------- Step 6: Neuron / Layer / MLP ----------
def test_step06_neuron():
    random.seed(0)
    n = Neuron(3)
    assert count(n.parameters()) == 4, "3 weights + 1 bias"
    assert all(isinstance(p, Value) for p in n.parameters())
    assert isinstance(n([1.0, 2.0, 3.0]), Value)


def test_step06_linear_neuron_is_just_a_weighted_sum():
    random.seed(0)
    n = Neuron(2, nonlin=False)
    x = [0.5, -2.0]
    expected = sum(w.data * xi for w, xi in zip(n.w, x)) + n.b.data
    assert n(x).data == pytest.approx(expected)


def test_step06_layer():
    random.seed(0)
    layer = Layer(3, 4)
    assert count(layer.parameters()) == 16, "4 neurons x (3 weights + 1 bias)"
    out = layer([1.0, 2.0, 3.0])
    assert isinstance(out, list) and len(out) == 4


def test_step06_mlp_shape_and_params():
    random.seed(0)
    model = MLP(3, [4, 4, 1])
    assert count(model.parameters()) == (3 * 4 + 4) + (4 * 4 + 4) + (4 * 1 + 1)   # 41
    assert isinstance(model([1.0, -1.0, 0.5]), Value), "one output -> return a single Value"
    assert [n.nonlin for n in model.layers[-1].neurons] == [False], "last layer must be linear"
    assert all(n.nonlin for layer in model.layers[:-1] for n in layer.neurons)


def test_step06_zero_grad():
    random.seed(0)
    model = MLP(2, [3, 1])
    model([1.0, 2.0]).backward()
    assert model.layers[-1].neurons[0].b.grad == 1.0, "output bias gradient of a linear output is 1"
    model.zero_grad()
    assert all(p.grad == 0.0 for p in model.parameters())


def test_step06_gradient_check_every_parameter():
    """Nudge each parameter by +/- h and compare the slope with p.grad."""
    random.seed(1)
    model = MLP(2, [4, 3, 1])
    x = [0.7, -1.2]
    model.zero_grad()
    model(x).backward()
    h = 1e-6
    for i, p in enumerate(model.parameters()):
        old = p.data
        p.data = old + h
        up = model(x).data
        p.data = old - h
        dn = model(x).data
        p.data = old
        assert p.grad == pytest.approx((up - dn) / (2 * h), rel=1e-4, abs=1e-4), f"parameter {i}"


# ---------- Step 7: the model can learn ----------
def train_tiny(seed):
    """100 steps of gradient descent on 4 points. Returns (first loss, last loss)."""
    random.seed(seed)
    model = MLP(3, [4, 4, 1])
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]

    def loss_fn():
        return sum((model(x) - y) ** 2 for x, y in zip(xs, ys))

    first = loss_fn().data
    for _ in range(100):
        model.zero_grad()
        loss = loss_fn()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.05 * p.grad
    return first, loss_fn().data


def test_step07_loss_goes_down():
    # A single random start can be unlucky (especially with relu: "dead" neurons),
    # so try 10 starts and require most of them to at least halve the loss.
    results = [train_tiny(seed) for seed in range(10)]
    wins = sum(last < 0.5 * first for first, last in results)
    detail = ", ".join(f"{f:.2f}->{l:.2f}" for f, l in results)
    assert wins >= 6, f"only {wins}/10 runs halved the loss: {detail}"
