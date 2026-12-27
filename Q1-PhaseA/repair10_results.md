# Encoder repair test at $T=10$, $g=4$: results (2026-12-26)

Rules: `repair10_prereg.md`. Summary: `repair10_summary.py`. All six runs finished, none unstable.

| damage repaired | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| BP (`bpfpc`), from PC's $T=10$ predictor | 21.0% | 23.5% | 20.3% | 21.6% |
| PC throughout (`pc`), $T=10$ | 10.2% | 22.6% | 20.0% | 17.6% |
| paired difference (points) | -10.9 | -0.9 | -0.3 | -4.0 |
| earlier, $T=20$: BP | 44% | 48% | 29% | 40% |
| earlier, $T=20$: PC | 34% | -54% | 35% | 5% |

Held-out prediction error: BP 0.2131 / 0.2122 / 0.2115 (mean 0.2123), PC 0.2237 / 0.2210 / 0.2211 (mean 0.2219, +4.5%). CKA with V0 at the end: BP 0.889 / 0.883 / 0.887, PC 0.886 / 0.880 / 0.887. Highest loss after step 200: PC 0.153.

**Reading as coded:** "PC repairs the encoder on every seed; no difference from BP larger than BP's own seed spread".

**The label is loosely worded.** The tolerance was max(5 points, BP's seed range). BP's range is 3.2 points, so the 5-point floor applied. The mean difference (-4.0) is inside 5 points but larger than BP's range. The paper should say: "within the 5-point tolerance fixed in advance", and give the three differences. PC repaired less than BP on every seed.

**Lower than at $T=20$ for BP too.** BP repaired 40% from the $T=20$ predictors and 22% from the $T=10$ ones, with the same damage. The arms differ only in the starting predictor, so the amount of repair depends on that predictor; absolute repair must not be compared between the two settings. Why is not known.
