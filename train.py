"""
train.py - train your MLP on the moons dataset (Week 2, Step 7). You write all of it.

Outline (delete each comment as you implement it):
  1. Load data:   X, y = make_moons(n=100, noise=0.1); split into train/test.
  2. Build model: MLP(2, [16, 16, 1])
  3. Loss: for each point, score = model(x). Pick ONE and justify it in DEVLOG.md:
       - hinge:  mean of relu(1 - y_i * score_i)
       - MSE:    mean of (score_i - y_i) ** 2
     Optionally add L2 regularization: alpha * sum(p * p for p in parameters).
  4. Training loop (e.g. 100 steps):
       zero_grad -> forward -> loss -> backward -> p.data -= lr * p.grad for every parameter
     Print step, loss and training accuracy every 10 steps.
  5. Accuracy = fraction of points where sign(score) == y. Report train AND test accuracy.
  6. Time the whole loop with time.perf_counter() and print seconds per step.
"""
from data import make_moons, train_test_split
from nn import MLP


def main():
    raise NotImplementedError("Step 7")


if __name__ == "__main__":
    main()
