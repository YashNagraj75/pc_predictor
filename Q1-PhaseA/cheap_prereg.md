# Cheaper inference in training: pre-registration (2026-12-22, before any result)

User OK 2026-12-22. Job: `job_cheap.sh`, on a rented A6000. Notation: $T$ inference steps, $g$ power iterations for the gain, $\lambda$ output gain, $\rho$ precision.

**Question.** Does gain-matched PC still train the transformer predictor when each step uses less inference?

**Why both $T$ and $g$ change.** Step time on the A4000 (A0 rerun, findings/43), median-rule arm, BP 0.66 s:

| $T$ | $g$ | s/step | x BP |
|---|---|---|---|
| 20 | 12 (the paper) | 14.4 | 21.9 |
| 20 | 4 | 11.1 | 16.8 |
| 10 | 12 | 10.2 | 15.5 |
| 10 | 4 | 7.0 | 10.6 |

This fits about $1.0 + 0.41\,T + 0.42\,g$ seconds, so lowering $T$ alone leaves the power iterations as the largest cost. At $T=5$, $g=4$ the fit gives about 4.7 s (about 7x BP; not yet measured).

**Runs.** `epc_alm_blk4` (errors, $\rho=\max(1,\lambda/4)$ per prediction, multipliers), 10 blocks, lr $3\times10^{-3}$ (not searched again), 25 epochs, full split, seeds 0-2, no stop rule. Everything except $T$ and $g$ is as in the paper's gain-matched runs.

| setting | $T$ | $g$ |
|---|---|---|
| A | 10 | 4 |
| B | 5 | 4 |

Order: A seed 0, B seed 0, A seeds 1-2, B seeds 1-2. **User decision, 2026-12-22, before any run started: only seed 0 of A and B runs now; seeds 1-2 follow only if the user decides so after seeing seed 0.** The one-seed readings below apply until then. If seed 0 of a setting fails, its seeds 1-2 are not started and the user decides.

**Reference (existing runs, $T=20$, $g=12$).** Clean test nmse 0.1987 / 0.2245 / 0.2136: mean 0.2123, s.d. 0.0129. BP: 0.1897. Centred kNN of the predictions: 0.5535 / 0.5450 / 0.5530, mean 0.5505.

**Failed seed:** diverged, or clean nmse $\ge 0.25$.

**Readings, per setting, applied in order:**

| condition | reading |
|---|---|
| 2 or 3 failed seeds | "training breaks with this little inference" |
| 1 failed seed | "unreliable with this little inference" |
| none failed, mean nmse $\le 0.2252$ (reference mean + 1 s.d.) | "no worse than the 20-step runs, within their seed spread" |
| none failed, mean nmse above that | "trains, but less accurate than the 20-step runs" |

If fewer than 3 seeds finish and none failed: only "works on $n$ seed(s)" or "less accurate on $n$ seed(s)", with the same threshold on their mean. If the setting was ended early because seed 0 failed: "failed on seed 0; not continued".

**Also reported, no verdict:** the paired difference to the 20-step run of the same seed; centred kNN (flagged if its mean is more than 0.02 below 0.5505); logs with a collapse (median gain < 1, or loss > 0.35 after step 400); cosine to BP's gradient during training; s/step.

**Limits, stated in advance.**
- $T$ and $g$ change together, so a failure cannot be assigned to one of them.
- With three seeds and this spread, "no worse" does not mean "equal".
- At $T=1$ ePC's update is BP's. A success at small $T$ can therefore mean that PC was moved towards BP, and the paper must say so.
- Speed-ups in the paper need a timing on an idle GPU; the times in these logs are a guide.

**Seen before writing this.**
- An early run at $T=10$, $g=4$ with the *median* precision rule (seed 0) reached 0.2028. It was discarded because a GPU fault may have corrupted its gradients (findings/40, 41). The later $T=20$, $g=12$ run of that rule reached 0.2021.
- Cosine of one weight update to BP's gradient at the three trained gain-matched predictors, $g=12$: $T=5$ 0.977 / 0.951 / 0.895; $T=10$ 0.979 / 0.926 / 0.983; $T=20$ 0.962 / 0.786 / 0.942 (`extra2_results.md`).

**Not done:** learning-rate searches, $T=5$ or 10 with $g=12$, warm-started power iterations, other architectures.

## Amendment 1 (2026-12-23, after seed 0, before any run of seeds 1-2)

Seed 0 gave 0.1995 (A) and 0.2101 (B); see `cheap_results.md`. The user asked to continue the 5-step setting (B); seeds 1 and 2 of B run on a new A6000, together with the same seeds of A, which the paired comparison needs (proposed by the assistant; the user can drop A before the launch). Order: B seed 1, A seed 1, B seed 2, A seed 2 (paired by seed, so an early stop still leaves complete pairs). Settings, thresholds and readings are unchanged.

Added because of what seed 0 showed, descriptive only: the largest median gain in each run and the number of logs with cosine to BP below 0.9. At seed 0 the gain under B reached 2.7e8, under A 6.8e3.
