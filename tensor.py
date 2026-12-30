"""
tensor.py - Week 3 extension: the same engine, but each node holds a whole numpy array.

This is the part that is YOURS (it's not in Karpathy's video). It is also the part
that connects to ML systems: one matmul node replaces thousands of scalar nodes.

Layout fixed for the tests:
  Tensor(data)   data is converted to a float64 numpy array
  .data, .grad (numpy array, same shape as data, starts as zeros)
  ._backward, ._prev, ._op   same meaning as in Value
"""
import numpy as np


def unbroadcast(grad, shape):
    """Step 10. numpy broadcasting copied a smaller array across extra rows/axes in the
    forward pass. In the backward pass, sum the gradient over those axes so it has
    `shape` again. Cases to handle:
      - grad has MORE dimensions than shape        -> sum over the leading axes
      - shape has a 1 where grad has a bigger size  -> sum over that axis, keepdims=True
    Example: grad (32, 10), shape (10,)   -> grad.sum(axis=0)          -> (10,)
             grad (32, 10), shape (1, 10) -> grad.sum(axis=0, keepdims=True)
    """
    raise NotImplementedError("Step 10")


class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.shape}, op={self._op!r})"

    # ----- Step 9: elementwise ops and matmul -----
    def __add__(self, other):
        """Elementwise +. Wrap plain numbers / arrays in Tensor.
        Step 10: after broadcasting works, pass each grad through unbroadcast()."""
        raise NotImplementedError("Step 9")

    def __mul__(self, other):
        """Elementwise * (NOT matmul). d(a*b)/da = b, elementwise."""
        raise NotImplementedError("Step 9")

    def __matmul__(self, other):
        """2D matrix multiply C = A @ B, with A (n, k), B (k, m), C (n, m).
        Derive on paper first. Then check shapes: dA must be (n, k) and dB must be (k, m).
        Hint: the only way to combine dC (n, m) with B (k, m) into an (n, k) array is one matmul."""
        raise NotImplementedError("Step 9")

    def __pow__(self, exponent):
        """Elementwise power by a plain number."""
        raise NotImplementedError("Step 9")

    def __neg__(self):
        raise NotImplementedError("Step 9")

    def __sub__(self, other):
        raise NotImplementedError("Step 9")

    def __radd__(self, other):
        raise NotImplementedError("Step 9")

    def __rmul__(self, other):
        raise NotImplementedError("Step 9")

    def __rsub__(self, other):
        raise NotImplementedError("Step 9")

    def relu(self):
        raise NotImplementedError("Step 9")

    def sum(self):
        """Sum of ALL elements -> a Tensor holding a single number.
        Each input element affects the sum with slope 1."""
        raise NotImplementedError("Step 9")

    def mean(self):
        """Hint: build it from sum() and *, so it needs no new backward rule."""
        raise NotImplementedError("Step 9")

    def backward(self):
        """Same algorithm as Value.backward. The starting gradient is np.ones_like(self.data)."""
        raise NotImplementedError("Step 9")
