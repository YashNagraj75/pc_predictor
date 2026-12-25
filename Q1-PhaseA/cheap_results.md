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

# All three seeds (2026-12-24, second A6000)

Files: `pc_predictor-runs/a6000-cheap/` (seed 0) and `a6000-cheap-s12/` (seeds 1-2). Readings from `cheap_summary.py`.

| | seed 0 | seed 1 | seed 2 | mean | s.d. | over BP |
|---|---|---|---|---|---|---|
| BP | 0.1897 | 0.1896 | 0.1898 | 0.1897 | | |
| $T=20$, $g=12$ (earlier) | 0.1987 | 0.2245 (collapse) | 0.2136 | 0.2123 | 0.0130 | +11.9% |
| $T=10$, $g=4$ | 0.1995 | 0.1996 | 0.1984 | 0.1991 | 0.0006 | +5.0% |
| $T=5$, $g=4$ | 0.2101 | 0.2108 | 0.2046 | 0.2085 | 0.0034 | +9.9% |

**Readings (both settings):** "no worse than the 20-step runs, within their seed spread" (limit 0.2252). No failed seed and no collapse log in the six runs. Centred kNN means 0.5522 ($T=10$) and 0.5510 ($T=5$) against 0.5505: no flag.

| | largest median gain, seeds 0 / 1 / 2 | median cos to BP | lowest cos to BP | logs below 0.9 |
|---|---|---|---|---|
| $T=10$ | 6.8e3 / 9.4e3 / 7.8e3 | 0.997 / 0.997 / 0.998 | 0.993 / 0.989 / 0.996 | 0 / 0 / 0 |
| $T=5$ | 2.7e8 / 1.0e6 / 1.8e7 | 0.977 / 0.988 / 0.978 | 0.641 / 0.928 / 0.815 | 6 / 0 / 1 |

**Paired with the 20-step run of the same seed:** $T=10$ +0.0008 / -0.0249 / -0.0152; $T=5$ +0.0114 / -0.0137 / -0.0090. On seed 0 the 20-step run was slightly better than $T=10$.

**Limits.** The rule tested "no worse", not "better". $T$ and $g$ changed together. At $T=10$ the updates stay close to BP's (cosine at least 0.989 at every log), so part of the gain may come from being closer to BP. Three seeds without a collapse do not show that $T=10$ cannot collapse.

# ResNet predictor at $T=10$, $g=4$, all three seeds (2026-12-25)

Files: `pc_predictor-runs/a6000-cheap-rn/` (seeds 0-1, and seed 2 up to step 3705); seed 2 was finished on the lab's A4000 (`cheap_prereg.md`, amendment 3).

| clean nmse | seed 0 | seed 1 | seed 2 | mean | s.d. | over BP |
|---|---|---|---|---|---|---|
| BP (lr $10^{-2}$) | 0.2494 | 0.2493 | 0.2496 | 0.2494 | | |
| $T=20$, $g=12$ (earlier) | 0.3178 | 0.3342 | 0.3436 | 0.3319 | 0.0131 | +33.1% |
| $T=10$, $g=4$ | 0.2691 | 0.3293 | 0.2992 | 0.2992 | 0.0301 | +20.0% |

**Reading:** "no worse than the 20-step runs, within their seed spread" (limit 0.3450; no failed seed, no collapse log). Centred kNN 0.5455 / 0.5310 / 0.5430, mean 0.5398 (flag below 0.5240: no). $T=10$ is lower than $T=20$ on each seed, by 0.049, 0.005 and 0.044, but its spread is more than twice as large.

**Seen in the logs, no verdict.** In seeds 1 and 2 the cosine to BP fell late in training (seed 1: about 0.90 from step 3600; seed 2: 0.81-0.83 from step 4400) and the loss stopped improving; in seed 0 it stayed at 0.98-0.99 at every 400th step. The median gain fell to 50-150 in seed 1 but stayed above 1000 in seed 2, so a falling gain is not needed for the loss of accuracy.
