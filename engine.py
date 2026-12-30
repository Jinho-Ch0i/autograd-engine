"""
engine.py - a scalar autograd engine (Weeks 1-2).

You write every method body. The class layout (attribute and method names) is
fixed because the tests use it. Read each docstring, work the math out on paper
first, then write the code.
"""
import math


class Value:
    """A single number that remembers how it was computed, so it can compute gradients.

    data      : the number itself (float)
    grad      : d(final output) / d(this value), filled in by backward()
    _backward : a function that pushes this node's grad into its children's grads
    _prev     : the Values this one was computed from (its children in the graph)
    _op       : a label for the operation that produced it, for debugging ("+", "*", ...)
    """

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None   # leaf nodes have nothing to push backward
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    # ------------------------------------------------------------------
    # Step 1: forward pass. Each op returns a NEW Value whose _prev holds the
    # inputs. Let plain numbers work too:  Value(2) + 3  and  3 + Value(2).
    # Step 2 adds an _backward closure to __add__ and __mul__.
    # ------------------------------------------------------------------
    def __add__(self, other):
        """self + other.  If other is a plain number, wrap it in a Value first.
        Step 2: local derivative of a + b with respect to a is 1, and to b is 1."""
        raise NotImplementedError("Step 1")

    def __mul__(self, other):
        """self * other.
        Step 2: d(a*b)/da = b, d(a*b)/db = a."""
        raise NotImplementedError("Step 1")

    def __pow__(self, exponent):
        """self ** exponent, where exponent is a plain int or float (not a Value).
        Step 5: d(x**n)/dx = n * x**(n-1)."""
        raise NotImplementedError("Step 1")

    def __neg__(self):
        """-self.  Hint: build it from an op you already have, so you need no new backward rule."""
        raise NotImplementedError("Step 1")

    def __sub__(self, other):
        """self - other.  Hint: build it from + and negation."""
        raise NotImplementedError("Step 1")

    def __truediv__(self, other):
        """self / other.  Hint: a / b == a * b**-1, so it reuses * and **."""
        raise NotImplementedError("Step 1")

    # "Reflected" versions run when the LEFT side is a plain number, e.g. 3 + Value(2).
    # Python calls Value(2).__radd__(3). Think about which ones depend on order.
    def __radd__(self, other):
        raise NotImplementedError("Step 1")

    def __rmul__(self, other):
        raise NotImplementedError("Step 1")

    def __rsub__(self, other):
        """other - self   (careful: order matters)"""
        raise NotImplementedError("Step 1")

    def __rtruediv__(self, other):
        """other / self   (careful: order matters)"""
        raise NotImplementedError("Step 1")

    # ------------------------------------------------------------------
    # Step 5: nonlinear functions. Each needs its own _backward rule.
    # ------------------------------------------------------------------
    def tanh(self):
        """tanh(x).  d/dx tanh(x) = 1 - tanh(x)**2  (reuse the output you computed)."""
        raise NotImplementedError("Step 5")

    def exp(self):
        """e**x.  d/dx e**x = e**x."""
        raise NotImplementedError("Step 5")

    def relu(self):
        """max(0, x).  Derivative is 1 where x > 0, else 0."""
        raise NotImplementedError("Step 5")

    # ------------------------------------------------------------------
    # Step 3: backpropagation over the whole graph.
    # ------------------------------------------------------------------
    def backward(self):
        """Fill in .grad for every Value that self depends on.

        1. Put the graph in topological order: every node appears after all of its children.
        2. Set self.grad = 1.0 (d self / d self).
        3. Walk the order in REVERSE and call each node's _backward().

        Step 4 asks you to explain why the order matters, and why _backward must use +=.
        """
        raise NotImplementedError("Step 3")
