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

# The caught collapse: Tiny ImageNet seed 1, $T=20$, $g=12$ (2026-12-28)

Rules: `collapse_prereg.md`, amendments 1 and 2. Scan: `collapse_events.py`; restarts: `collapse_branch.py`; exploratory measurement: `collapse_runaway.py`.

**The run.** Loss 0.145 at step 2600, 0.448 at step 2610, no recovery up to step 3400. Two shorter jumps came before: loss 3.3 times the finished BP model's at step 2140 and 2.3 times at step 2450, both followed by recovery. (Between BP's logs the reference is the finished BP model on the same batch.)

## Restarts from step 2570 (140 steps, one run each)

| restart | first loss > 0.35 | loss at the end (mean of 10 steps) | steps with cosine to BP < 0.5 | predictions that moved by more than their own size |
|---|---|---|---|---|
| control | 2631 | 0.126 (recovered) | 13 | 6.0% |
| S: $T=10$, $g=4$ | 2618 | 0.450 | 42 | 10.3% |
| M: no multipliers | 2632 | 0.448 | 38 | 10.2% |
| G: 100 power iterations | 2621 | recovered; still running when written (step 2686) | 5 (to step 2668) | 1.5% (to step 2668) |
| C: those predictions left out of the update | never (max 0.189) | 0.128 | 0 | 1.04% (left out) |
| L: learning rate x 0.3 | never (max 0.188) | 0.123 | 7 | 1.0% |
| B: BP | never (max 0.187) | 0.118 | 0 | - |

**By the registered rule** C, L and B prevent the collapse; S, M and G do not. The control collapsed again, so the restarts count. C left out 1.04% of the predictions (1491 of 143360), just above the 1% limit that amendment 2 set for the sentence "failed relaxations of a few predictions caused this collapse". The limit is therefore missed; the paper has to give the share and not use that sentence as a registered result.

**Validity.** One gradient of the restart code differs from the original code's by 0.4% at step 2000 and by 10% at step 2570 (the same code run twice gives identical numbers), and ten steps end 0.7% and 1.1% away from the original while the original moves 1.7%. The restarts therefore do not retrace the original run; late in this run the update itself is sensitive to rounding. The control collapsed 21 steps later than the original.

## Order of events (step 2)

- **The registered "leads" test does not discriminate.** With only 6 snapshots in the reference window, every quantity leaves its range within 80 steps, long before the onset. No conclusion.
- **Descriptive.** Runaway predictions appear before the hidden states grow: the largest movement is 0.2-0.5 at steps 1600-1850 and reaches 2.0 at step 1900 and 3.8 at step 2120, while the mean squared size of the hidden states stays at 2.1-2.4. The first jump (step 2140) then leaves the states larger (5.4-5.8 after it, 8-11 after the second) and more alike across tokens (shared part 0.50, then 0.71, then 0.82-0.86).
- **After the jump** almost all predictions run away (up to 1004 of 1024 in the control), and PC's update is nearly unrelated to BP's (cosine 0.01-0.16). This is probably why a collapse rarely heals.

## Why predictions run away (exploratory, 512 predictions per model)

| model | ran away, normal step | largest movement | ran away, quarter step |
|---|---|---|---|
| this run, step 1600 | 0 | 0.14 | 0 |
| this run, step 2400 | 0 | 0.96 | 0 |
| this run, step 2600 | 10 | 45.6 | 0 (largest 0.56) |
| finished $T=10$ models, seeds 0 / 1 / 2 (at $T=10$) | 0 / 0 / 0 | 0.011 / 0.034 / 0.005 | |
| finished BP model | 0 | 0.042 | 0 |

- The step size and the precision are set once, from the gain at the start of the relaxation: $\eta = 0.9/(\rho+\lambda)$ with $\rho=\lambda/4$. In the linear picture this is stable only while the gain on the way stays below about 2.5 times its starting value ($2/\eta-\rho$).
- For the 10 runaway predictions the gain grows by a median factor of 12 (up to 97) during the relaxation; for the others the median is 1.0. Their energy rises to 4 times its starting value instead of falling.
- They do **not** start with a high gain: their median is 1200 against 2670 for all, so they get a large step.
- With a quarter of the step, none of the 512 runs away.

**Reading.** In this run the step size, fixed at the start of the inference, is too large for about 1% of the predictions, whose gain grows while the states move. They overshoot, and their wrong and unlimited signal damages the network. Neither the multipliers nor the accuracy of the starting gain is the cause here.

**Limits.** One run and one event; each restart was run once, and the timing of a collapse varies. $T=10$ does not prevent the collapse from this state; the finished $T=10$ models have no runaway predictions, but they were measured at the end of training, where the learning rate is near zero (their snapshots were deleted). Whether the same mechanism explains the CIFAR-10 collapse, or the ResNet's drift, is not tested. No remedy has been run from scratch.
