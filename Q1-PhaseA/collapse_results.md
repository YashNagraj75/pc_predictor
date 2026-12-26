# Collapse study: result of the replay (2026-12-26)

Rules: `collapse_prereg.md`. CIFAR-10 seed 1, $T=20$, $g=12$, replayed to step 1450 on the same machine (RTX A4000).

**Not exact, and no collapse.** At step 1 the loss is identical and the cosine and the gain differ in the 7th significant digit (0.43134204 / 0.43134227; 18.918161 / 18.918159). The runs then separate:

| step | loss, original / replay | median gain, original / replay | cosine to BP, original / replay |
|---|---|---|---|
| 200 | 0.1032 / 0.1089 | 3975 / 4727 | 0.997 / 0.998 |
| 600 | 0.1107 / 0.1139 | 4410 / 5349 | 0.973 / 0.997 |
| 800 | 0.1375 / 0.1088 | 454 / 8698 | 0.994 / 0.996 |
| 1000 | 0.0876 / 0.0807 | 943 / 14041 | 0.988 / 0.996 |
| 1200 | 0.1165 / 0.1046 | 1179 / 18599 | 0.987 / 0.996 |
| 1400 | 0.4536 / 0.1023 | 0 / 14291 | 1.000 / 0.996 |

**What this shows.** With the same seed, settings and data order, a difference at rounding level decided whether this run collapsed by step 1450. The seed alone does not fix the outcome.

**What it does not show.** The cause. The replay stops at step 1450, so it does not show that this run would never collapse. The source of the first difference is unknown (GPU arithmetic, or the code changes between the two runs). In the original the gain was low from step 800 on, 600 steps before the collapse, but healthy Tiny ImageNet runs at $T=10$ had gains of the same size.

**Steps 2 and 3 of the plan (order of events, branches) cannot be done from this replay,** because it has no collapse. By the plan, another attempt is a new decision for the user.
