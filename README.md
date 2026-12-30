# Autograd Engine: step-by-step project guide

**What you'll build:** a small automatic-differentiation library (like the core of PyTorch's `loss.backward()`), a neural-network library on top of it, and a vectorized numpy version. Then you'll train it, measure it, and write it up.

**Time:** about 20-25 hours over 4 weeks (about 5-6 hours a week, next to interview prep).
**Main resource:** Andrej Karpathy, *"The spelled-out intro to neural networks and backpropagation: building micrograd"* (YouTube, about 2.5 hours), and its repo [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd).

When this file is replaced by your own README (Step 13), move these directions to `GUIDE.md`.

---

## Rules for this project
1. **Watch a section of the video, pause, close it, then write the code yourself.** Don't type along while the video plays. If you get stuck for 20 minutes, rewatch that section once and close it again.
2. **Don't open micrograd's `engine.py` or `nn.py` until your tests pass.** After that, compare them with yours and write the differences in `DEVLOG.md`.
3. **AI use:** it can explain concepts, explain error messages, and review code *you* wrote ("what's wrong with my `backward()`?"). It must **not write** anything in `engine.py`, `nn.py` or `tensor.py`. It *may* write plotting code or help you format the README.
4. **Write the math on paper before the code** for every backward rule.
5. **Log every session in `DEVLOG.md`** (10 minutes). This is where your interview stories come from.
6. **Commit after every step that passes**, e.g. `git commit -m "step 3: backward with topological sort"`.

---

## Files
| File | Who writes it | Purpose |
|---|---|---|
| `engine.py` | **you** | `Value`: one number plus its gradient (Week 1) |
| `nn.py` | **you** | `Neuron`, `Layer`, `MLP` (Week 2) |
| `train.py` | **you** | Training on the moons dataset (Week 2) |
| `tensor.py` | **you** | `Tensor`: the same idea on numpy arrays (Week 3) |
| `data.py` | provided | Toy 2D dataset, train/test split |
| `tests/` | provided | Checks for every step. They're there to catch your bugs, not to show you the answer. |
| `DEVLOG.md` | **you** | Your notes, bugs, measurements |
| `PROGRESS.md` | **you** | Checklist of steps and the numbers you'll put in the README |
| `GITHUB_GUIDE.md` | provided | How to put this on GitHub and record your progress there |

The skeleton files fix the class, attribute and method names (the tests depend on them). Every method body is yours to write.

---

## Step 0: Setup (30 min)

On your laptop (macOS/Linux; on Windows use WSL or replace `source .venv/bin/activate` with `.venv\Scripts\activate`):

```bash
# 1. Make your own GitHub repo, e.g. "autograd-engine", and copy this folder into it.
cd autograd-engine
git init            # skip if you cloned an empty GitHub repo

# 2. Virtual environment and packages
python3 -m venv .venv
source .venv/bin/activate
pip install pytest                 # enough for Weeks 1-2
pip install numpy matplotlib       # Week 2 plots, Week 3 tensor engine
pip install torch                  # optional: lets the PyTorch comparison tests run
# .gitignore is already included, so .venv/ won't be committed.
# For pushing to GitHub and logging progress, follow GITHUB_GUIDE.md.

# 3. Run the tests. Everything should FAIL or SKIP right now. That's expected.
pytest -q
```
Every test should fail with `NotImplementedError` or be skipped (about 50 failures with numpy and torch installed, 38 with neither). If `pytest` says it can't import `engine`, make sure you're running it from the `autograd-engine/` folder.

**How to run one step:** `pytest -k step01 -v`. `-k` selects tests whose names contain `step01`, and `-v` lists each test by name. Work until that step is all green, then move on. Tests marked `s` were skipped because torch or numpy isn't installed; that's fine.

---

## Week 1: The `Value` engine (about 6 hours)

### Step 1: Forward pass (1 hour) | `pytest -k step01 -v`
Watch the video up to where `Value` gets `__add__` and `__mul__`. Then implement every operator in `engine.py` *without* gradients yet.
- Each op returns a **new** `Value` and stores its inputs in `_children`. That set of links **is** the computation graph.
- Wrap plain numbers: `other = other if isinstance(other, Value) else Value(other)`.
- Build `-`, `/` and negation from `+`, `*` and `**`, so they need no backward rules of their own.
- Reflected ops (`__radd__`, `__rsub__`, ...) run for `3 + Value(2)`. Order matters for `-` and `/`.

**Focus on:** why storing `_prev` turns ordinary arithmetic into a graph you can walk backward.

### Step 2: Local derivatives by hand (1 hour) | `pytest -k step02 -v`
1. On paper, with `a=2, b=-3, c=10, f=-2` and `L = (a*b + c) * f`, compute `dL/da, dL/db, dL/dc, dL/df` by hand using the chain rule. (Answers: 6, -4, -2, 4.) Photograph the page or type it into `DEVLOG.md`.
2. In `__add__` and `__mul__`, define a function `_backward()` inside the method that adds `local derivative x out.grad` to each input's `.grad`, then assign it: `out._backward = _backward`.

**Focus on:** the chain rule in one sentence: *my gradient = (how much I change the output locally) x (the gradient that arrived from above).* Be able to say it out loud.

### Step 3: `backward()` over the whole graph (1.5 hours) | `pytest -k step03 -v`
Implement `Value.backward()`:
1. **Topological sort:** a depth-first search that appends a node only *after* all of its children have been visited. Use a `visited` set.
2. Set `self.grad = 1.0`.
3. Call `_backward()` on each node in **reverse** topological order.

**Focus on:** *why reverse topological order?* A node may only push its gradient down after **every** node that uses it has finished adding into its `.grad`. Write that answer in your own words in `DEVLOG.md`.

### Step 4: Shared nodes and the `+=` bug (1 hour) | `pytest -k step04 -v`
**Do this on purpose:** temporarily change `+=` to `=` in `__add__`'s backward, run `pytest -k step04`, and watch `test_step04_same_value_twice_add` fail. Then fix it.
- `b = a + a` uses `a` twice. Both paths carry gradient, and the **multivariable chain rule says they add**.
- This is also why PyTorch *accumulates* gradients, and why training loops call `zero_grad()`.

**Write this one up in `DEVLOG.md` as a STAR story** ("I found that gradients were wrong when a variable was reused..."). It's your best interview story from this project.

### Step 5: More operations (1.5 hours) | `pytest -k step05 -v`
Implement `__pow__` (backward), `tanh`, `exp` and `relu`, each with its own `_backward`.
- `tanh`: reuse the output `t` in the derivative `1 - t**2` instead of recomputing it.
- `relu`: the derivative at exactly 0 is a convention; pick 0.
- The tests compare your gradients with **finite differences**: `(f(x+h) - f(x-h)) / 2h`. Read `numerical_grads` in `tests/test_engine.py` and understand it. This is the standard way to check any gradient code.
- If torch is installed, `test_step05_matches_pytorch` also compares a large expression against PyTorch with `torch.allclose`.

**Focus on:** why the check uses a *central* difference and a tolerance instead of `==` (floating-point rounding; the central difference has error proportional to h^2, not h).

**Week 1 checkpoint:** `pytest tests/test_engine.py` all green. Without notes, you can explain the computation graph, why topological order is needed, and why gradients accumulate. Commit, and tag it: `git tag week1`.

---

## Week 2: Neural network and training (about 5 hours)

### Step 6: `Neuron`, `Layer`, `MLP` (1.5 hours) | `pytest -k step06 -v`
Fill in `nn.py`.
- `Neuron(nin)`: `nin` random weights in [-1, 1] and a bias. `__call__` computes `activation(dot(w, x) + b)`.
- **The last layer must be linear** (`nonlin=False`). Otherwise outputs are squashed into (-1, 1) by tanh or can never go negative with relu. Write down why that matters for your loss.
- `parameters()` returns every weight and bias. For `MLP(3, [4, 4, 1])` that's 41. Check the arithmetic yourself.
- Choose **tanh or relu** for hidden layers (both pass the tests) and note why in `DEVLOG.md`.
- `test_step06_gradient_check_every_parameter` nudges *every* weight and compares the slope with `.grad`. If it fails, your engine still has a bug.

### Step 7: Training on moons (2 hours) | `pytest -k step07 -v`, then `python train.py`
Follow the outline in `train.py`:
- The loop order is **zero_grad -> forward -> loss -> backward -> update**. Try forgetting `zero_grad` once and note what happens to the loss.
- Start with `MLP(2, [16, 16, 1])`, 100 steps, learning rate about 0.1-1.0. A simple schedule like `lr = 1.0 - 0.9 * step / 100` often helps.
- Print loss and accuracy every 10 steps. Report **test** accuracy, not just training accuracy.
- Time it with `time.perf_counter()`. Expect roughly **1 second per step**: every multiply is a Python object. Write the number down. Week 3 is about that number.
- Optional: plot the decision boundary with matplotlib. AI can help with plotting code.

**Target:** test accuracy >= 95% on `make_moons(n=100, noise=0.1)`.

### Step 8: Experiments (1.5 hours)
Run each experiment and record it in a table in `DEVLOG.md`:

| Experiment | Change | Final loss | Test acc | Sec/step |
|---|---|---|---|---|
| baseline | 16-16, lr schedule | | | |
| lr too high | lr = 5 | | | |
| lr too low | lr = 0.01 | | | |
| tiny model | [2, 1] | | | |
| no zero_grad | removed | | | |
| tanh vs relu | swap | | | |

**Focus on:** explaining each result (why a high learning rate diverges, why the tiny model underfits).

**Week 2 checkpoint:** all of `tests/test_nn.py` passes, `train.py` reaches >= 95% test accuracy, and you've filled in the experiment table. Now open micrograd's `engine.py` and `nn.py`, compare them with yours, and write the differences down. `git tag week2`.

---

## Week 3: Tensor engine (your own extension, about 6-8 hours)
This part isn't in the video. It's what makes the project yours, and it's the part that relates to ML systems. Needs `pip install numpy`.

### Step 9: Ops on whole arrays (3 hours) | `pytest -k step09 -v`
Implement `tensor.py`: `+`, `*`, `@`, `**`, `relu`, `sum`, `mean`, `backward`. The algorithm is the same as `Value`, but `.grad` is an array with the **same shape as `.data`**.
- **Derive the matmul gradient on paper first.** For `C = A @ B` with A (n, k), B (k, m), work a 2x2 example by hand, then check shapes: `dA` must be (n, k) and `dB` must be (k, m). There's only one way to combine `dC` with `B` (or `A`) into those shapes. This derivation is a common interview question.
- `sum()` sends a gradient of 1 to every element, which in numpy is `np.ones_like(...) * out.grad`.

### Step 10: Broadcasting (1.5 hours) | `pytest -k step10 -v`
`X @ W + b` with b of shape (m,) works because numpy **copies** `b` across every row. Backward must undo that copy by **summing** over the rows. Implement `unbroadcast(grad, shape)` and use it in `+`, `-` and `*`.
- **Focus on:** why a copied value's gradient is a sum. It's the Step 4 `+=` rule again, now on whole arrays.

### Step 11: Full model and benchmark (2-3 hours) | `pytest -k step11 -v`
1. Train the same moons model with the tensor engine: `X` as an (N, 2) array, weights `W1 (2,16)`, `b1 (16,)`, and so on. Check that you get similar accuracy.
2. **Benchmark** seconds per training step, using the same model, data and number of steps, and record the medians:

| Engine | Sec/step | Speedup vs scalar |
|---|---|---|
| Scalar `Value` | | 1x |
| Your `Tensor` (numpy) | | |
| PyTorch (CPU, same model) | | |

3. Then increase the dataset to 10,000 points and the hidden size to 128 (skip the scalar engine; it would take far too long). How does your `Tensor` compare with PyTorch now?

**Focus on (your ML systems talking points):** *Why* is the tensor engine so much faster? (Interpreter overhead for each Python object vs. one call into numpy's compiled loops; numpy uses contiguous memory and optimized matrix-multiply libraries.) What is the **memory cost** of the graph? (Every intermediate result is kept until `backward()` finishes.) Where does your time go? Try `python -m cProfile -s cumtime train_tensor.py`.

**Week 3 checkpoint:** all of `tests/test_tensor.py` passes (the PyTorch test too, if torch is installed), plus the benchmark table. `git tag week3`.

---

## Week 4: Polish (about 4 hours)

### Step 12: Rewrite from memory (1 hour)
In a new empty file, write `Value` with `+`, `*`, `tanh` and `backward()` **from memory**, with no notes. Run the Step 1-4 tests against it (temporarily rename it to `engine.py`). Anything you couldn't remember is what you should review before interviews.

### Step 13: Final README (1.5 hours)
Move this guide to `GUIDE.md` and write `README.md` for a recruiter who will read it for 60 seconds:
1. One sentence: what it is and why it matters.
2. **Results table:** test accuracy and the benchmark table from Step 11, plus the machine it ran on (CPU model, RAM, Python and numpy versions).
3. "How it works" in 3-5 bullets: computation graph, topological sort, gradient accumulation, broadcasting, gradient checking.
4. How to run it: `pip install -r requirements.txt`, `pytest`, `python train.py`.
5. A picture: the decision boundary or the loss curve.

### Step 14: Interview prep (1.5 hours)
Answer each question out loud in under 2 minutes, then write a short version in `DEVLOG.md`:
1. Walk me through what happens when I call `loss.backward()`.
2. Why do you need a topological sort? What breaks if you skip it?
3. Why `+=` instead of `=`? Why does PyTorch make you call `zero_grad()`?
4. How did you know your gradients were correct?
5. Why reverse-mode instead of forward-mode differentiation for neural networks? (One output, many inputs: one backward pass gives every gradient.)
6. Derive the gradient of `A @ B`. What about with a broadcast bias?
7. Why is the tensor version faster, and by how much? What would you do to make it faster still?
8. What's the hardest bug you hit? (Your Step 4 story, or a better one from your log.)
9. What would you add next? (Some ideas: softmax cross-entropy and MNIST digits, an Adam optimizer, freeing graph memory after backward, a C extension for one op.)
10. What did your version do differently from micrograd, and why?

### Resume bullet (fill in your real numbers)
> **Autograd Engine** | Python, NumPy
> - Built a reverse-mode automatic differentiation engine and neural-network library from scratch; verified gradients against finite differences and PyTorch (`allclose`, atol 1e-6) across N unit tests
> - Extended the scalar engine to a vectorized NumPy tensor engine with broadcasting-aware gradients, cutting training time per step from X s to Y ms (Zx speedup)
> - Trained an MLP to W% test accuracy on a nonlinear 2D classification task

---

## When something goes wrong
| Symptom | Likely cause |
|---|---|
| `AttributeError: 'float' object has no attribute 'data'` | You forgot to wrap a plain number in `Value` (or a reflected op is missing) |
| Gradients are exactly half or missing on reused variables | `=` instead of `+=` in a `_backward` |
| Some gradients are 0 that shouldn't be | Wrong order in `backward()`, or `_backward` wasn't assigned to `out` |
| Loss grows or becomes `nan` | Learning rate too high, or you forgot `zero_grad()` |
| Loss stuck, accuracy about 50% | Last layer isn't linear, or relu neurons all died (try tanh, or a smaller lr) |
| Tensor grad has the wrong shape | Missing `unbroadcast`, or matmul gradient transposed the wrong way |
| `RecursionError` on a big graph | Your recursive topological sort is too deep; rewrite it with an explicit stack (good talking point) |
