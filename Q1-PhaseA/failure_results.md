# Why standard PC fails early: results, transformer seed 0 (2026-12-29)

Rules: `failure_prereg.md`. Numbers: first 200 steps, fixed batch of 128 predictions.

## Registered questions

| question | verdict | numbers |
|---|---|---|
| Q1 low precision raises the gain | **no** (one half fails) | gain at step 200 over BP's: `std` 806, `err` 462 (both $\ge10$: met); `hi` 245 (needed $\le3$: not met) |
| Q2 the update itself pushes the gain up | **no** (one half fails) | larger push than BP's gradient in `std` 18 of 22 measurements (82%), in `err` 5 of 22 (23%; the first five, steps 5-30) |
| Q3 the gain relative to the precision destroys the signal | **no** (narrowly) | errors, 20 steps, at `std`'s weights of steps 50 / 100 / 200: $\rho=1$ 0.056 / 0.008 / 0.007 ($<0.5$: met); $\rho=\lambda/4$ 0.772 / 0.714 / 0.854 (needed $\ge0.9$: not met); rank correlation in `err` $-0.76$ (needed $\le-0.8$: not met) |
| Q4 which change keeps the signal | only **both** | median cosine, steps 100-200: `std` 0.005, `err` 0.011, `prec` 0.31 (lost); `hi` 0.75 (between); `both` 0.945, `ours` 0.999 (kept) |
| Q5 rescue | **yes** | median cosine 0.997; loss 0.471 at step 100, 0.147 at step 200 (BP 0.142) |
| Q6 wrong destination or too few steps | **not decided** by the rule | end-point cosine 0.002, but the solver's residual is 0.10-0.96 (limit 0.05) |

**By the registered text the claim "standard PC raises its own output gain and this destroys its signal" is not supported, and "PC rewards gain" is dropped.**

## Inference-budget test (`std` weights)

| cosine to BP | step 0 | step 50 | step 100 | step 200 |
|---|---|---|---|---|
| states, $\rho=1$: 20 / 1280 steps | 0.469 / -0.001 | 0.043 / 0.038 | 0.005 / 0.002 | 0.005 / 0.004 |
| errors, $\rho=1$: 20 / 320 steps | 0.020 / 0.040 | 0.056 / 0.039 | 0.008 / 0.004 | 0.007 / 0.008 |
| states, $\rho=\lambda/4$: 20 / 320 / 1280 steps | 0.957 / 0.367 / 0.054 | 0.477 / 0.797 / 0.781 | 0.481 / 0.822 / 0.754 | 0.485 / 0.877 / 0.871 |
| errors, $\rho=\lambda/4$: 20 / 320 steps | 0.307 / 0.267 | 0.772 / 0.761 | 0.714 / 0.692 | 0.854 / 0.847 |

At precision 1, 64 times more inference does not bring the signal back at any step, and makes it worse at step 0. With the matched precision, more state steps do help from step 50 on.

## Seen, not asked (exploratory)

- `hi` ($\rho=1000$, no multipliers) follows BP while the gain is well below the precision: cosine at least 0.993 up to $\lambda/\rho=0.45$ (step 70), 0.964 at 1.3, 0.79 at 9.4, about 0.69 beyond 60. Its gain leaves BP's at about the same time. In Q1 the choice of 1000 was wrong for "far above the gain": BP's own gain reaches 736 by step 200. The earlier full run at $\rho=1000$ with multipliers had stayed at BP's gain.
- The gain at step 200 is within 10 times BP's only in `prec` (8.0), `ours` (4.6) and `rescue` (2.4). `both` reaches 79 times BP's and still keeps the signal: a high gain alone does not destroy it.
- The weights' actual change points towards higher gain in the first 10 steps of `std`, `err` and `both` (cosine 0.12 to 0.21) and away from it in `bp`, `hi` and `ours` (-0.01 to -0.07).
- In `std` the early layers hardly learn: relative weight change by step 30 about 1e-4 in nodes 0 to 4 of 20 (0.001 in node 6), against 0.07 to 0.08 in BP.

## Multipliers: what earlier runs already show (2026-12-29, exploratory, all seed 0, transformer, $T=20$ unless stated)

| comparison | with multipliers | without |
|---|---|---|
| $\rho=1000$, step 200: cosine to BP, gain | 1.000, 875 (full run) | 0.685, $1.8\times10^5$ (`hi`) |
| precision tied to the gain, steps 100-200: median cosine, update size over BP's, loss at step 200 | 0.999, 1.08, 0.140 (`ours`, $T=10$) | 0.945, 0.52, 0.159 (`both`, $T=20$) |
| same weights (`ours`, steps 5-200, 22 measurements): median cosine | 0.996 (10 steps) | 0.919 (finished inference, linearised); lower in 22 of 22 |
| 5 epochs, median rule, validation error at lr 3e-4 / 1e-3 / 3e-3 | 0.232 / 0.210 / 0.202 | 0.301 / 0.229 / 0.231 |
| 25 epochs, median rule, test error, each at its own learning rate | 0.2021 | 0.2059 |
| cosine below 0.9 at logged points of those 25-epoch runs | 1 of 27 | 14 of 26 |
| $\rho=1$, errors, 25 epochs, test error | 0.678: fails as well | (200 steps only: signal lost) |

The multipliers clearly bring the update closer to BP's and speed up early training. For the final error the difference is 2% on one seed, smaller than the spread between seeds: not shown. They do not make $\rho=1$ work.

## Transformer seed 1 (2026-12-29, 16:05 IST)

First 200 steps; the budget test for seed 1 is still queued, so A1, A2 and the fixed-weights half of Q3 are open.

| original rule | seed 1 | verdict |
|---|---|---|
| Q1 | gain at step 200 over BP's: `std` 753, `err` 344, `hi` 274 (needed $\le3$) | no, as on seed 0 |
| Q2 | `std` 16 of 22 (73%), `err` 5 of 22 (23%) | no, as on seed 0 |
| Q3 | rank correlation in `err` $-0.91$ (met); fixed-weights half open | open |
| Q4 | median cosine, steps 100-200: `std` 0.006, `err` 0.009, `prec` 0.33 (lost); `hi` 0.69 (between); `both` 0.941, `ours` 0.998 (kept) | same as seed 0 |
| Q5 | `rescue` 0.997 | yes |
| Q6 | end-point cosine 0.002; solver residual 0.09-0.87 | not decided |

| amendment 1 | seed 1 | verdict |
|---|---|---|
| A1, A2 | budget test queued | open |
| A3 | `hi`: lowest cosine 0.997 at $\lambda/\rho\le0.5$ (11 measurements), highest 0.854 at $\lambda/\rho\ge5$ (11) | **met** |
| A4 | `rescue` median cosine 0.997; loss 0.138 against BP's 0.130 (+6.1%) | **met** |
| A5 | early change towards gain: `std` 0.13, `err` 0.19, `both` 0.19; `bp` -0.04, `hi` -0.04 | **met** |

Loss at step 200: `bp` 0.130, `ours` 0.128, `rescue` 0.138, `prec` 0.159, `hi` 0.197, `both` 0.213, `err` 0.368, `std` 0.487. `both` keeps the direction but lags in loss, more than on seed 0 (0.159).

The new statement needs A1 and A3: A3 holds, A1 is open.

# Complete (2026-12-29, 21:50 IST): budget test of seed 1, arm `hi5`, ResNet

## Transformer seed 1: the open rules

| rule | seed 1 | verdict |
|---|---|---|
| A1 more inference does not help at $\rho=1$ (all $<0.2$) | highest of the three settings at steps 50 / 100 / 200: 0.040 / 0.006 / 0.007 | **met** |
| A2 more state steps help at $\rho=\lambda/4$ (gain in cosine $\ge0.2$) | +0.31 / +0.31 / +0.38 (20 to 320 steps) | **met** |
| Q3, fixed weights | $\rho=1$: 0.050 / 0.008 / 0.007 (met); $\rho=\lambda/4$: 0.793 / 0.645 / 0.807 (needed $\ge0.9$) | no, as on seed 0 |

**The statement of amendment 1 needed A1 and A3: both are met on the fresh seed, and so are A2, A4 and A5.** The original Q1-Q3 stay unmet, so "standard PC raises its own gain and this destroys its signal" stays out.

## `hi5` (errors, fixed $\rho=10^5$, no multipliers)

| | seed 0 | seed 1 | rule |
|---|---|---|---|
| gain at step 200 over BP's | 1.04 | 1.01 | $\le3$ |
| lowest cosine, 25 measurements | 1.00000 | 0.99999 | $\ge0.99$ |
| loss at step 200 against BP's | +0.02% | +0.01% | within 10% |

**Met on both seeds.** The gain never exceeded 0.8% of the precision. At this precision PC computes BP's update, as the theory says it must, so this confirms the mechanism and is no advantage over BP.

## ResNet seed 0 (arms `bp`, `std`, `both`, `ours`)

| | median cosine, steps 100-200 | update size over BP's | loss at step 200 | gain at step 200 over BP's |
|---|---|---|---|---|
| `bp` | 1 | 1 | 0.242 | 1 |
| `std` | 0.059 (lost) | 0.009 | 0.397 | 229 |
| `both` | 0.815 (neither kept nor lost) | 0.46 | 0.291 | 60 |
| `ours` | 0.995 (kept) | 1.04 | 0.254 | 6.2 |

- Q2 for `std`: 21 of 22 (95%), met here; it failed on both transformer seeds, and `err` was not run.
- Q6: end-point cosine 0.033 with a solver residual of at most 2.4%: **even finished (linearised) inference is wrong**. No budget test was run on the ResNet.
- `both` does not keep the signal by the 0.9 limit. "Matched precision and errors together are enough" therefore holds for the transformer only; on the ResNet only the full method keeps it.
- `both` and `ours` differ in the multipliers and in $T$ (20 and 10). More steps do not explain it on the transformer: at fixed weights, 20 to 320 error steps leave the cosine at $\rho=\lambda/4$ unchanged (within 0.05).
