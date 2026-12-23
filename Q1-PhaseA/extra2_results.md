# Follow-up runs, round 2: results (readings as fixed in extra2_prereg.md)

## B. Path test, 2026-12-22: the negative control passes

The $\rho=1000$ run, which follows BP's gradient, matches BP step 975 (median over nodes 13-18; range 975-4611). Bar: at least 195. Reading: **"a run with BP's gradient does not lag"**. Gain-matched PC: 57 / 45 / 35. Descriptive: median-rule $\lambda/4$ with multipliers 129, without 45; $\lambda/16$ 42 ("mixed"); errors at $\rho=1$ and states at $\lambda/4$ are off BP's path.

## A. Precision dial, 2026-12-22

**Validity check: failed as written, then explained.** Gain-matched seed 1 gave 0.786 at $k=4$, $T=20$; the earlier screen gave 0.874 and the tolerance was 0.03. The other three checkpoints agree within 0.005. Diagnostic (`dial_check.py`): on this seed a relative input change of $10^{-7}$ moves the 4-batch mean between 0.754 and 0.932 with the *old* code and between 0.815 and 0.950 with the new code. Both are exactly repeatable within a process. The difference is rounding sensitivity at high gain, not a fault in the sweep. Consequence: any single cosine at gain-matched seed 1 is uncertain by about 0.1.

1. **Bound: "the linear bound does not describe the trained predictors in these settings".** BP-trained predictors: at or above the bound for at least 99.4% of predictions in every cell. Gain-matched predictors: 58-66% at $k\le1$, 75-89% at $k=4$, 94-98% at $k=16$, over 99% at $k=64$. (`dial_lincheck.py`: with the residual scaled by 0.1 or less on the untrained network it always holds, so the code is right and the failures are nonlinearity.)
2. **More inference steps: "more steps do not bring it closer in practice".** $T=160$ minus $T=20$, gain-matched seeds 0/1/2: +0.002 / -0.195 / -0.017 (seed 1 is rounding-sensitive; the other two show no gain either). On the untrained network, descriptively, it does converge: 0.31 at $T=20$, 0.97 at $T=40$, 0.99 at $T=160$.
3. **Shorter inference: "shorter inference changes the update"** at $T=5$ and $T=10$. Cosine to the $T=20$ update: gain-matched 0.967 / 0.773 / 0.941 ($T=5$), 0.959 / 0.766 / 0.974 ($T=10$); BP-trained at least 0.990 and 0.997. Tiny ImageNet therefore uses $T=20$, as pre-registered.
4. **Dial** (cosine to BP's gradient, $T=20$, mean of 3 seeds):

| $\rho$ | gain-matched, mult | gain-matched, no mult | BP-trained, mult | BP-trained, no mult |
|---|---|---|---|---|
| $4\lambda$ | 0.992 | 0.979 | 1.000 | 0.999 |
| $\lambda$ | 0.967 | 0.902 | 1.000 | 0.986 |
| $\lambda/4$ | 0.897 | 0.746 | 0.996 | 0.904 |
| $\lambda/16$ | 0.876 | 0.682 | 0.996 | 0.758 |
| $\lambda/64$ | 0.759 | 0.577 | 0.855 | 0.583 |

## Changes to make in the paper (after part C)

- Section 4: say that the bound describes BP-trained predictors but not gain-matched ones; do not present it as an explanation of trained PC.
- Section 4: qualify "inference that converged would give BP's gradient": on trained gain-matched predictors, going from 20 to 160 steps did not bring the update closer.
- Section 6: add the negative control ($\rho=1000$ matches step 975) next to the lag claim, and to Appendix F.
- Appendix D: add the dial table and the rounding sensitivity of seed 1.

## C. Fixed $\rho=100$, seed 0, 2026-12-23

| seed 0 | clean nmse | centred kNN | median gain, last logs | cos to BP, last log |
|---|---|---|---|---|
| BP | 0.1897 | 0.5550 | not used | 1 |
| $\rho=1000$ | 0.1897 | 0.5535 | 291 | 1.000 |
| $\rho=\lambda/4$ per prediction | 0.1987 | 0.5535 | 8.6e4 | 0.970 |
| $\rho=100$ | 0.2128 | 0.5500 | 3.7e5 | 0.343 |

$v=0.2128\le0.2253$, share of logs with $\lambda>400$: $s=0.54\ge0.30$, no collapse log. **Reading as pre-registered: "training succeeded with the precision below a quarter of the gain for much of the run: keeping up is not needed".** The draft's condition must be rewritten.

What happened: until step 2200 the gain stayed at 240-730 and the cosine at 0.996 or above. From step 2400 the cosine was unstable (0.51-0.998). From step 3600 the gain was 6e4-4e5, the cosine 0.33-0.60, and the update 20% of BP's in size at step 3600 and 3-4% after it. The run still did not fail.

Not part of the reading: the runaway came late, under a decaying learning rate, so an early one could still be fatal. At $\rho=1$ the gain passed 1e6 within 1600 steps and training failed. The error is worse than at $\rho=1000$ on the same seed. One seed.

Path test (descriptive): matched BP step 83 (72-87), verdict "mixed"; between gain-matched PC (57 / 45 / 35) and $\rho=1000$ (975).
