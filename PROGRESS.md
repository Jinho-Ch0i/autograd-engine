# Progress

Tick a box (change `[ ]` to `[x]`) only when that step's tests pass, and commit it with the step.
Started: YYYY-MM-DD

## Week 1: Value engine
- [ ] Step 0: setup, repo pushed, tests run (all fail)
- [ ] Step 1: forward ops (`pytest -k step01`)
- [ ] Step 2: local derivatives by hand (`pytest -k step02`) + hand calculation in DEVLOG
- [ ] Step 3: backward() with topological sort (`pytest -k step03`)
- [ ] Step 4: shared nodes, the += bug (`pytest -k step04`) + STAR story in DEVLOG
- [ ] Step 5: pow, tanh, exp, relu (`pytest -k step05`)
- [ ] Week 1 tag pushed (`week1`)

## Week 2: Neural network and training
- [ ] Step 6: Neuron, Layer, MLP (`pytest -k step06`)
- [ ] Step 7: training on moons (`pytest -k step07`), test accuracy: ___%
- [ ] Step 8: experiment table in DEVLOG
- [ ] Compared my code with micrograd, differences written down
- [ ] Week 2 tag pushed (`week2`)

## Week 3: Tensor engine
- [ ] Step 9: elementwise ops, matmul, sum, mean (`pytest -k step09`)
- [ ] Step 10: broadcasting / unbroadcast (`pytest -k step10`)
- [ ] Step 11: full MLP + PyTorch check (`pytest -k step11`), speedup vs scalar: ___x
- [ ] Week 3 tag pushed (`week3`)

## Week 4: Polish
- [ ] Step 12: rewrote Value from memory, tests 1-4 pass
- [ ] Step 13: final README (results table, picture, how it works), WRITEUP.md
- [ ] Step 14: answered all 10 interview questions in DEVLOG
- [ ] v1.0 release, repo pinned, resume updated

## Numbers to copy into the README
| What | Value | Date | Machine |
|---|---|---|---|
| Test accuracy (scalar MLP) | | | |
| Sec/step, scalar engine | | | |
| Sec/step, tensor engine | | | |
| Sec/step, PyTorch CPU | | | |
| Number of tests passing | | | |
