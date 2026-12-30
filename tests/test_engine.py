"""
Tests for engine.py (Weeks 1). Run one step at a time:
    pytest -k step01 -v
Gradients are checked two ways:
  - finite differences on plain floats (always runs, no installs needed)
  - PyTorch in float64 (runs only if torch is installed; otherwise skipped)
"""
import math

import pytest

from engine import Value


# ---------- helpers ----------
def tanh(x): return x.tanh() if isinstance(x, Value) else math.tanh(x)
def exp(x):  return x.exp() if isinstance(x, Value) else math.exp(x)
def relu(x): return x.relu() if isinstance(x, Value) else max(0.0, x)


def numerical_grads(f, xs, h=1e-6):
    """Central difference (f(x+h) - f(x-h)) / 2h on plain floats: the ground truth."""
    grads = []
    for i in range(len(xs)):
        up, dn = list(xs), list(xs)
        up[i] += h
        dn[i] -= h
        grads.append((f(*up) - f(*dn)) / (2 * h))
    return grads


def check_grads(f, xs, tol=1e-4):
    vals = [Value(x) for x in xs]
    out = f(*vals)
    assert isinstance(out, Value), "f should return a Value"
    assert out.data == pytest.approx(f(*xs), rel=1e-9, abs=1e-12), "forward value is wrong"
    out.backward()
    expected = numerical_grads(f, xs)
    for i, (v, g) in enumerate(zip(vals, expected)):
        assert v.grad == pytest.approx(g, rel=tol, abs=tol), f"grad of input {i}: got {v.grad}, expected {g}"


# ---------- Step 1: forward pass ----------
def test_step01_add():
    assert (Value(2) + Value(3)).data == 5
    assert (Value(2) + 3).data == 5
    assert (3 + Value(2)).data == 5


def test_step01_mul():
    assert (Value(2) * Value(-3)).data == -6
    assert (Value(2) * 4).data == 8
    assert (4 * Value(2)).data == 8


def test_step01_neg_sub():
    assert (-Value(2)).data == -2
    assert (Value(5) - Value(2)).data == 3
    assert (Value(2) - 5).data == -3
    assert (5 - Value(2)).data == 3


def test_step01_div_pow():
    assert (Value(6) / Value(3)).data == pytest.approx(2)
    assert (Value(6) / 3).data == pytest.approx(2)
    assert (6 / Value(3)).data == pytest.approx(2)
    assert (Value(3) ** 2).data == pytest.approx(9)
    assert (Value(4) ** 0.5).data == pytest.approx(2)
    assert (Value(2) ** -1).data == pytest.approx(0.5)


def test_step01_builds_graph():
    a, b = Value(2), Value(3)
    c = a * b
    assert c is not a and c is not b, "ops must return a new Value"
    assert a in c._prev and b in c._prev, "the result must remember its inputs in _prev"
    assert a.data == 2 and b.data == 3, "inputs must not be modified"


# ---------- Step 2: local derivatives, called by hand ----------
def test_step02_mul_backward_by_hand():
    a, b = Value(2), Value(-3)
    c = a * b
    c.grad = 1.0
    c._backward()
    assert a.grad == -3 and b.grad == 2


def test_step02_add_backward_uses_out_grad():
    a, b = Value(2), Value(-3)
    d = a + b
    d.grad = 5.0                 # pretend the gradient arriving from above is 5
    d._backward()
    assert a.grad == 5 and b.grad == 5, "chain rule: local derivative (1) times out.grad (5)"


# ---------- Step 3: backward() over the graph ----------
def test_step03_simple_graph():
    a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
    L = (a * b + c) * f            # = (-6 + 10) * -2 = -8
    L.backward()
    assert L.data == -8
    assert L.grad == 1.0
    assert (a.grad, b.grad, c.grad, f.grad) == (6.0, -4.0, -2.0, 4.0)


def test_step03_neuron_without_activation():
    x1, x2, w1, w2, b = Value(2.0), Value(0.5), Value(-3.0), Value(1.0), Value(4.0)
    n = x1 * w1 + x2 * w2 + b          # -6 + 0.5 + 4 = -1.5
    n.backward()
    assert n.data == -1.5
    assert (x1.grad, x2.grad, w1.grad, w2.grad, b.grad) == (-3.0, 1.0, 2.0, 0.5, 1.0)


# ---------- Step 4: shared nodes (gradient accumulation) and order ----------
def test_step04_same_value_twice_add():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2.0, "a is used twice: the two gradient paths must ADD (+=), not overwrite"


def test_step04_same_value_twice_mul():
    a = Value(3.0)
    b = a * a
    b.backward()
    assert a.grad == 6.0


def test_step04_diamond():
    x = Value(2.0)
    u = x * 3
    v = x + 1
    out = u * v                     # 3x(x+1): derivative 6x + 3 = 15 at x = 2
    out.backward()
    assert x.grad == pytest.approx(15.0)


def test_step04_order_matters():
    # z is used by w and by out. If z._backward() runs before z has collected
    # ALL of its gradient, x and y get the wrong answer.
    check_grads(lambda x, y: (x * y + x) * (x * y), [1.5, -2.0])


def test_step04_long_chain():
    x = Value(1.0)
    y = x
    for _ in range(100):
        y = y * 1.01
    y.backward()
    assert x.grad == pytest.approx(1.01 ** 100)


# ---------- Step 5: more ops, checked against finite differences ----------
@pytest.mark.parametrize("x", [-1.3, 0.2, 2.0])
def test_step05_tanh(x):
    check_grads(lambda a: tanh(a), [x])


@pytest.mark.parametrize("x", [-2.0, 0.0, 1.5])
def test_step05_exp(x):
    check_grads(lambda a: exp(a), [x])


@pytest.mark.parametrize("x", [-2.0, 3.0])
def test_step05_relu(x):
    check_grads(lambda a: relu(a), [x])


@pytest.mark.parametrize("n", [2, 3, -1, 0.5, -2.5])
def test_step05_pow(n):
    check_grads(lambda a: a ** n, [1.7])


def test_step05_div_and_reflected_ops():
    check_grads(lambda a, b: a / b, [3.0, -1.5])
    check_grads(lambda a: 2.0 / a, [0.8])
    check_grads(lambda a: 5.0 - a, [0.8])
    check_grads(lambda a: 3.0 * a + 1.0, [0.8])


def test_step05_neuron_like():
    x1, x2, w1, w2, b = Value(2.0), Value(0.0), Value(-3.0), Value(1.0), Value(6.8813735870195432)
    o = tanh(x1 * w1 + x2 * w2 + b)     # Karpathy's example: o is about 0.7071
    o.backward()
    assert o.data == pytest.approx(0.7071, abs=1e-4)
    assert x1.grad == pytest.approx(-1.5, abs=1e-4)
    assert w1.grad == pytest.approx(1.0, abs=1e-4)
    assert w2.grad == pytest.approx(0.0, abs=1e-9)


def test_step05_tanh_from_exp():
    # tanh written out with exp and division must match the built-in tanh
    check_grads(lambda a: (exp(2 * a) - 1) / (exp(2 * a) + 1), [0.6])


def big_expression(a, b):
    c = a + b
    d = a * b + b ** 3
    c = c + c + 1
    c = c + 1 + c + (-a)
    d = d + d * 2 + relu(b + a)
    d = d + 3 * d + relu(b - a)
    e = c - d
    f = e ** 2
    g = f / 2.0
    g = g + 10.0 / f
    return g


def test_step05_big_expression():
    check_grads(big_expression, [-4.0, 2.0], tol=1e-3)


def test_step05_matches_pytorch():
    torch = pytest.importorskip("torch")
    a, b = Value(-4.0), Value(2.0)
    g = big_expression(a, b)
    g.backward()

    at = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    gt = big_expression(at, bt)
    gt.backward()

    assert torch.allclose(torch.tensor(g.data, dtype=torch.float64), gt.detach(), atol=1e-6)
    assert torch.allclose(torch.tensor(a.grad, dtype=torch.float64), at.grad, atol=1e-6)
    assert torch.allclose(torch.tensor(b.grad, dtype=torch.float64), bt.grad, atol=1e-6)
