"""
nn.py - a tiny neural-network library built on Value (Week 2, Step 6).

Layout is fixed for the tests:
  Neuron.w (list of Value), Neuron.b (Value), Neuron.nonlin (bool)
  Layer.neurons (list of Neuron)
  MLP.layers (list of Layer)
"""
import random

from engine import Value


class Module:
    def zero_grad(self):
        """Set .grad = 0 on every parameter. Why is this needed before each backward()?"""
        raise NotImplementedError("Step 6")

    def parameters(self):
        return []


class Neuron(Module):
    def __init__(self, nin, nonlin=True):
        """nin random weights in [-1, 1] and one bias (0 is fine).
        nonlin=False means a linear output (no activation): used for the last layer."""
        raise NotImplementedError("Step 6")

    def __call__(self, x):
        """x: list of nin numbers or Values. Return one Value:
        activation(sum(w_i * x_i) + b), or the plain sum if nonlin is False.
        Pick tanh or relu for the activation and write down why in DEVLOG.md."""
        raise NotImplementedError("Step 6")

    def parameters(self):
        raise NotImplementedError("Step 6")


class Layer(Module):
    def __init__(self, nin, nout, **kwargs):
        """nout neurons, each taking nin inputs. Pass **kwargs (nonlin) to each Neuron."""
        raise NotImplementedError("Step 6")

    def __call__(self, x):
        """Return a list with one output per neuron."""
        raise NotImplementedError("Step 6")

    def parameters(self):
        raise NotImplementedError("Step 6")


class MLP(Module):
    def __init__(self, nin, nouts):
        """nouts is a list of layer sizes, e.g. MLP(3, [4, 4, 1]).
        Every layer has a nonlinearity EXCEPT the last one."""
        raise NotImplementedError("Step 6")

    def __call__(self, x):
        """Feed x through each layer in order. If the last layer has one output,
        return that single Value instead of a one-element list."""
        raise NotImplementedError("Step 6")

    def parameters(self):
        raise NotImplementedError("Step 6")
