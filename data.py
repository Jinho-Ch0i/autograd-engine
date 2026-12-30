"""
data.py - a toy 2D dataset (provided boilerplate; not part of what you're graded on).

make_moons: two interleaving half circles. Not separable by a straight line, so the
network must learn a curved boundary. Labels are -1 and +1 (handy for hinge loss).
Pure Python on purpose, so Weeks 1-2 need no installs.
"""
import math
import random


def make_moons(n=100, noise=0.1, seed=0):
    """Return (X, y): X is a list of [x1, x2] floats, y is a list of -1 / +1."""
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0:                      # upper moon
            x1, x2, label = math.cos(t), math.sin(t), -1
        else:                               # lower moon, shifted
            x1, x2, label = 1 - math.cos(t), 0.5 - math.sin(t), 1
        X.append([x1 + rng.gauss(0, noise), x2 + rng.gauss(0, noise)])
        y.append(label)
    return X, y


def train_test_split(X, y, test_fraction=0.2, seed=0):
    """Shuffle, then split. Report accuracy on the TEST part in your README."""
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    cut = int(len(idx) * (1 - test_fraction))
    tr, te = idx[:cut], idx[cut:]
    return [X[i] for i in tr], [y[i] for i in tr], [X[i] for i in te], [y[i] for i in te]
