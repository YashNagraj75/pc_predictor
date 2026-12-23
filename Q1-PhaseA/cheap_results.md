# Cheaper inference in training: seed 0 results (2026-12-22/23, A6000, commit 451951f)

Readings fixed beforehand in `cheap_prereg.md`. Files: `pc_predictor-runs/a6000-cheap/`. GPU gate passed (GPU vs CPU rel at most 1.9e-5).

| seed 0 | clean nmse | centred kNN | cos to BP, median / min | s/step (A6000, from logs) | final median gain |
|---|---|---|---|---|---|
| $T=10$, $g=4$ | 0.1995 | 0.5565 | 0.997 / 0.993 | 4.19 | 4.0e3 |
| $T=5$, $g=4$ | 0.2101 | 0.5555 | 0.977 / 0.641 | 3.08 | 2.2e8 |
| $T=20$, $g=12$ (earlier) | 0.1987 | 0.5535 | see the paper | not comparable | 8.6e4 |
| BP (earlier) | 0.1897 | 0.5550 | 1 | not comparable | not logged |

**Readings:** both settings "works on 1 seed(s)" (limit 0.2252). No collapse log in either run.

**Not covered by the readings, seen in the logs:** at $T=5$ the median gain rose from about 2e3 (step 2800) to 2.7e8 (step 4800) and the cosine fell to 0.64-0.80 at five logs; at $T=10$ the gain stayed below 7e3. The untrained network's update at $T=5$ has cosine 0.001 to BP's, and it still trained.

**Limits.** One seed, and seed 0 is the best of the three 20-step seeds. $T$ and $g$ changed together. Seeds 1-2 not run (user decides).
