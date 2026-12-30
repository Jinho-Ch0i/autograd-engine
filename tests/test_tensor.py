"""
Tests for tensor.py (Week 3). Needs numpy:  pip install numpy
    pytest -k step09 -v    pytest -k step10 -v    pytest -k step11 -v
"""
import pytest

np = pytest.importorskip("numpy")

from tensor import Tensor  # noqa: E402


def numerical_grad(f, arrays, i, h=1e-6):
    """Finite-difference gradient of scalar f(*arrays) with respect to arrays[i]."""
    x = arrays[i]
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + h
        up = f(*arrays)
        x[idx] = old - h
        dn = f(*arrays)
        x[idx] = old
        g[idx] = (up - dn) / (2 * h)
    return g


def check(f_tensor, f_numpy, arrays, tol=1e-5):
    """f_tensor builds the graph with Tensors; f_numpy computes the same scalar with numpy."""
    arrays = [np.array(a, dtype=np.float64) for a in arrays]
    ts = [Tensor(a.copy()) for a in arrays]
    out = f_tensor(*ts)
    assert out.data.size == 1, "the function under test must end in a single number"
    assert out.data.item() == pytest.approx(f_numpy(*arrays), rel=1e-9, abs=1e-12), "forward value is wrong"
    out.backward()
    for i, t in enumerate(ts):
        expected = numerical_grad(f_numpy, arrays, i)
        assert t.grad.shape == t.data.shape, f"input {i}: grad shape {t.grad.shape} != data shape {t.data.shape}"
        assert np.allclose(t.grad, expected, atol=tol, rtol=tol), f"input {i}: gradient mismatch"


rng = np.random.default_rng(0)
A = rng.normal(size=(3, 4))
B = rng.normal(size=(4, 2))
C = rng.normal(size=(3, 4))


# ---------- Step 9 ----------
def test_step09_forward():
    a, b = Tensor(A), Tensor(B)
    assert np.allclose((a @ b).data, A @ B)
    assert np.allclose((a + Tensor(C)).data, A + C)
    assert np.allclose((a * Tensor(C)).data, A * C)
    assert a.sum().data.item() == pytest.approx(A.sum())
    assert a.mean().data.item() == pytest.approx(A.mean())


def test_step09_sum_grad():
    check(lambda a: a.sum(), lambda a: a.sum(), [A])


def test_step09_elementwise_grads():
    check(lambda a, c: (a * c + a).sum(), lambda a, c: (a * c + a).sum(), [A, C])
    check(lambda a, c: (a - c).sum(), lambda a, c: (a - c).sum(), [A, C])
    check(lambda a: (a ** 2).sum(), lambda a: (a ** 2).sum(), [A])
    check(lambda a: a.relu().sum(), lambda a: np.maximum(a, 0).sum(), [A])
    check(lambda a: a.mean(), lambda a: a.mean(), [A])


def test_step09_matmul_grad():
    check(lambda a, b: (a @ b).sum(), lambda a, b: (a @ b).sum(), [A, B])
    check(lambda a, b: ((a @ b) ** 2).sum(), lambda a, b: ((a @ b) ** 2).sum(), [A, B])


def test_step09_shared_tensor():
    check(lambda a: (a * a + a).sum(), lambda a: (a * a + a).sum(), [A])


# ---------- Step 10: broadcasting ----------
def test_step10_bias_1d():
    bias = rng.normal(size=(2,))
    check(lambda a, b, c: ((a @ b + c) ** 2).sum(), lambda a, b, c: ((a @ b + c) ** 2).sum(), [A, B, bias])


def test_step10_bias_row():
    bias = rng.normal(size=(1, 2))
    check(lambda a, b, c: ((a @ b + c) ** 2).sum(), lambda a, b, c: ((a @ b + c) ** 2).sum(), [A, B, bias])


def test_step10_scalar_broadcast():
    check(lambda a: (a * 2.0 + 1.0).sum(), lambda a: (a * 2.0 + 1.0).sum(), [A])
    check(lambda a: (3.0 - a).sum(), lambda a: (3.0 - a).sum(), [A])


# ---------- Step 11: a full 2-layer MLP loss ----------
def mlp_loss_tensor(X, W1, b1, W2, b2, Y):
    return (((X @ W1 + b1).relu() @ W2 + b2 - Y) ** 2).mean()


def mlp_loss_numpy(X, W1, b1, W2, b2, Y):
    return ((np.maximum(X @ W1 + b1, 0) @ W2 + b2 - Y) ** 2).mean()


def test_step11_mlp_grads():
    X = rng.normal(size=(8, 3))
    W1, b1 = rng.normal(size=(3, 5)), rng.normal(size=(5,))
    W2, b2 = rng.normal(size=(5, 1)), rng.normal(size=(1,))
    Y = rng.normal(size=(8, 1))
    check(mlp_loss_tensor, mlp_loss_numpy, [X, W1, b1, W2, b2, Y])


def test_step11_matches_pytorch():
    torch = pytest.importorskip("torch")
    X = rng.normal(size=(8, 3))
    params = [rng.normal(size=(3, 5)), rng.normal(size=(5,)), rng.normal(size=(5, 1)), rng.normal(size=(1,))]
    Y = rng.normal(size=(8, 1))

    mine = [Tensor(p.copy()) for p in params]
    loss = mlp_loss_tensor(Tensor(X), *mine, Tensor(Y))
    loss.backward()

    theirs = [torch.tensor(p, requires_grad=True) for p in params]
    W1, b1, W2, b2 = theirs
    tloss = ((torch.relu(torch.tensor(X) @ W1 + b1) @ W2 + b2 - torch.tensor(Y)) ** 2).mean()
    tloss.backward()

    assert torch.allclose(torch.tensor(loss.data.item(), dtype=torch.float64), tloss.detach(), atol=1e-6)
    for m, t in zip(mine, theirs):
        assert torch.allclose(torch.from_numpy(m.grad), t.grad, atol=1e-6)
