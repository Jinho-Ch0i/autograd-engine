# How to document your progress on GitHub

Goal: by the end, anyone who opens your repo (a recruiter, an interviewer, you before an interview) can see **what you built, that it works, and how you built it over time.** A history of small, honest commits spread over weeks is itself evidence that you did the work.

What you'll set up:
1. A GitHub repo with a clean history (one commit per step).
2. `PROGRESS.md`: a checklist you tick off as you go.
3. `DEVLOG.md`: your session notes (already in the folder).
4. Tags for each week, so you can show "here's my Week 1 version."
5. Optional: Issues and Milestones to plan steps, and automatic tests on every push.
6. At the end: a README with results, pictures and a write-up.

---

## Part 1: One-time setup (30-45 minutes)

### 1.1 Install git and log in
1. Install git: macOS `xcode-select --install` | Windows: install "Git for Windows" (or use WSL) | Linux: `sudo apt install git`.
2. Tell git who you are (use the email on your GitHub account so commits link to your profile):
   ```bash
   git config --global user.name "Jinho Choi"
   git config --global user.email "you@example.com"
   git config --global init.defaultBranch main
   ```
3. Log in to GitHub from the terminal. The easiest way is the GitHub CLI:
   ```bash
   # install: macOS "brew install gh" | Windows "winget install GitHub.cli" | Linux: see cli.github.com
   gh auth login        # choose GitHub.com -> HTTPS -> log in with a web browser
   ```
   If you'd rather not use the CLI, GitHub Desktop or a personal access token also work.

### 1.2 Create the repo
1. On github.com: **New repository**.
   - Name: `autograd-engine`
   - Description: "Reverse-mode autodiff engine and neural-net library from scratch in Python (in progress)"
   - **Public** (so recruiters can see it)
   - Leave "Add a README", ".gitignore" and "license" **unchecked** (you already have files).
2. Copy the folder to your laptop (download it from this workspace, or recreate the files), then:
   ```bash
   cd autograd-engine
   git init
   git add .gitignore README.md GITHUB_GUIDE.md PROGRESS.md DEVLOG.md requirements.txt \
           engine.py nn.py tensor.py data.py train.py tests/
   git status                       # check: no .venv/ or __pycache__/ in the list
   git commit -m "Project scaffold: skeleton files, tests, guide"
   git remote add origin https://github.com/<your-username>/autograd-engine.git
   git push -u origin main
   ```
3. Refresh the GitHub page. You should see your files and one commit.

### 1.3 Make the repo look cared for (5 minutes)
On the repo page, click the gear icon next to **About**:
- Add topics: `autograd`, `backpropagation`, `deep-learning`, `python`, `numpy`, `from-scratch`.
- Later, after Week 4, pin the repo on your profile (Profile -> Customize your pins).

---

## Part 2: The routine for every work session

Follow this loop each time you sit down:

```
1. git pull                          (only matters if you work on two computers)
2. work on the step
3. pytest -k stepNN -v               (NN = the step number with 2 digits, e.g. step03)
4. write the DEVLOG.md entry         (10 minutes; template is in the file)
5. tick the box in PROGRESS.md       (only when that step's tests pass)
6. git add <the files you changed>
7. git commit -m "<message>"
8. git push
```

### Commit message format
Use the same pattern every time, so the history reads like a progress report:

```
step 03: backward() with topological sort

- DFS appends a node after its children; walk in reverse
- pytest -k step03: 2 passed
- devlog: why reverse order is needed
```
- **First line:** `step NN: what now works` (under about 60 characters).
- **Blank line, then details:** what you did, and the test result.
- Write the message with `git commit` (no `-m`) to get an editor for multi-line messages, or use several `-m` flags: `git commit -m "step 03: backward() with topological sort" -m "pytest -k step03: 2 passed"`.

Other kinds of commits:
| Situation | First line example |
|---|---|
| Stopping in the middle of a step | `wip step 05: tanh and exp forward, backward not done` |
| Fixing a bug you found later | `fix: gradient accumulation used = instead of +=` |
| Only notes | `devlog: step 08 experiment table` |
| Benchmarks or results | `results: tensor engine benchmark (37x vs scalar)` |
| README or docs | `docs: README results table and decision boundary plot` |

Rules:
- **Commit small and often**: at least once per session, ideally once per step. Twenty small commits look much better than "added everything" at the end.
- **Add files by name** (`git add engine.py DEVLOG.md`), not `git add .`, so nothing accidental slips in.
- **Never commit** `.venv/`, `__pycache__/`, big datasets, or anything with passwords or API keys. `.gitignore` already blocks the first three.
- **Don't rewrite history after pushing.** It's fine to have a "fix:" commit; that's a real record of a bug you found.

### Tag each finished week
When a weekly checkpoint in the README is complete:
```bash
git tag -a week1 -m "Week 1: scalar Value engine, all step01-05 tests pass"
git push origin week1
```
On GitHub, **Releases -> Draft a new release -> choose tag `week1`** and paste 3-5 lines from your devlog (what works, one number, one bug you fixed). This makes a clean timeline: week1, week2, week3, v1.0.

---

## Part 3: Track the plan with Issues and Milestones (optional, 20 minutes)

This is how teams track work, and it gives you a visible plan. Skip it if `PROGRESS.md` is enough for you.

1. **Milestones:** repo -> Issues -> Milestones -> New milestone. Create `Week 1: Value engine`, `Week 2: NN + training`, `Week 3: Tensor engine`, `Week 4: Polish`. Give each a due date.
2. **One issue per step:** Issues -> New issue, e.g. title `Step 03: backward() with topological sort`, assigned to the Week 1 milestone, with a short checklist in the body:
   ```
   - [ ] topological sort (DFS + visited set)
   - [ ] reverse-order _backward calls
   - [ ] pytest -k step03 passes
   - [ ] devlog: why reverse order
   ```
3. **Close issues from commits:** put `closes #3` in the commit message details (issue number 3). When you push, GitHub closes the issue and links it to the commit.
4. Write bugs you find as issues too ("Gradients wrong when a variable is reused"), then close them with the fix commit. That record is useful for interview stories.

---

## Part 4: Run the tests automatically on every push (optional, after Step 1 passes)

GitHub Actions can run `pytest` on each push and show a green check next to every commit. Add it **after** Step 1 passes, because your tests start out failing.

1. Create the file `.github/workflows/tests.yml` with this content:
   ```yaml
   name: tests
   on: [push, pull_request]
   jobs:
     test:
       runs-on: ubuntu-latest
       env:
         # Update this as you finish steps, e.g. "step01 or step02 or step03".
         # After Week 3, delete the -k option in the last line to run everything.
         STEPS: "step01"
       steps:
         - uses: actions/checkout@v4
         - uses: actions/setup-python@v5
           with:
             python-version: "3.11"
         - run: pip install pytest numpy
         - run: pytest -v -k "$STEPS"
   ```
   If GitHub shows a warning that an action version is outdated, check the latest major version on that action's GitHub page (github.com/actions/checkout, github.com/actions/setup-python) and update the `@v` number.
2. Commit and push: `git add .github/workflows/tests.yml && git commit -m "ci: run tests on push" && git push`.
3. Open the repo's **Actions** tab to watch it run. A red X means a test failed; click it to read the output.
4. Each time you finish a step, add it to `STEPS` in the same commit.
5. When it's green, add a badge to the top of your README:
   ```markdown
   ![tests](https://github.com/<your-username>/autograd-engine/actions/workflows/tests.yml/badge.svg)
   ```

---

## Part 5: Record results and pictures as you go

- **Numbers:** whenever you measure something (accuracy, seconds per step, speedup), put it in `DEVLOG.md` the same day, with the date and the machine (for example "MacBook Air M2, Python 3.11, numpy 2.x"). You'll copy these into the README later.
- **Pictures:** save plots into an `images/` folder and commit them:
  ```python
  plt.savefig("images/decision_boundary.png", dpi=150, bbox_inches="tight")
  ```
  Show them in markdown with `![Decision boundary](images/decision_boundary.png)`.
- **Benchmark script:** keep the code that produced each table in the repo (for example `benchmark.py`), so anyone can rerun it. Interviewers like "here's how to reproduce my numbers."

---

## Part 6: Finish (Week 4, Step 13)

1. **Move the guide out of the way:**
   ```bash
   git mv README.md GUIDE.md
   ```
   Then write a new `README.md`. Use this outline:
   ```markdown
   # Autograd Engine
   ![tests](...badge...)

   A from-scratch reverse-mode automatic differentiation engine and neural-network
   library in Python, plus a vectorized NumPy version. Gradients are checked against
   finite differences and PyTorch.

   ## Results
   | Engine | Sec/step | Speedup |
   |---|---|---|
   | Scalar Value | ... | 1x |
   | NumPy Tensor | ... | ...x |
   | PyTorch CPU | ... | ...x |
   Test accuracy on moons (n=100, noise=0.1): ...%
   Measured on: <CPU>, Python <ver>, NumPy <ver>

   ![Decision boundary](images/decision_boundary.png)

   ## How it works
   - Every operation creates a node that remembers its inputs (a computation graph)
   - backward() sorts the graph topologically and applies the chain rule in reverse
   - Gradients accumulate (+=) because a value can be used more than once
   - The tensor engine sums gradients over broadcast dimensions
   - Correctness: finite-difference checks plus torch.allclose(atol=1e-6)

   ## Run it
   pip install -r requirements.txt
   pytest
   python train.py

   ## What I learned / what's next
   2-4 sentences. Link to WRITEUP.md and DEVLOG.md.
   ```
2. **Write-up (`WRITEUP.md`, about 800-1500 words):** what you built, the hardest bug, the matmul gradient derivation, and the speedup and why. Write it after the work is done, using your devlog. You can also post it on a blog (dev.to, Medium, Hashnode) and link to it from the README.
3. **Release v1.0:** tag `v1.0` and draft a release with the results table.
4. **Link it everywhere:** pin it on your GitHub profile, add the repo URL to your resume next to the project title, and put it on LinkedIn under Projects.
5. **Honest description of AI use (recommended):** one line in the README, for example "AI tools were used for explanations, code review and plotting code; the engine, nn and tensor code is my own." It matches the rules you're following and answers the question before anyone asks.

---

## Cheat sheet

| I want to... | Command |
|---|---|
| See what changed | `git status`, then `git diff` |
| Save a step | `git add engine.py DEVLOG.md PROGRESS.md` then `git commit -m "step 03: ..."` then `git push` |
| See my history | `git log --oneline --graph` |
| Undo changes to a file I haven't committed | `git restore engine.py` (this throws away the changes) |
| Fix the last commit message (**before** pushing) | `git commit --amend` |
| I committed `.venv` by accident | `git rm -r --cached .venv` then commit; check `.gitignore` |
| Push was rejected ("fetch first") | `git pull --rebase` then `git push` |
| Try an idea without breaking main | `git switch -c try-adam` ... later `git switch main` and `git merge try-adam` |
| Look at my Week 1 version | `git switch --detach week1` (go back with `git switch main`) |
