# Why standard PC fails early: plan and rules (2026-12-28, before any of these runs)

User decision 2026-12-28: base the paper on "problem, cause, solution", and run this study first, after checking the newest literature.

## What is already known (literature check, 2026-12-28)

- *The error reaches early layers too weakly or too late when the states are relaxed.* Shown several times: ePC (Goemaere et al.), muPC (Innocenti et al. 2025), Meta-PCN (Ha et al. 2026), Qi et al. 2026, Error Highways, PC-ALM, Circular PC. **We do not claim this.**
- *The conditioning of inference grows during training*, and the match between PC's energy and the loss gets worse with training. Reported by muPC and named there as not solved. No cause was found in what we read.
- *At equilibrium, PC's energy is the squared error divided by a rescaling* that contains the squared sensitivity of the output to the internal errors (Innocenti et al. 2024, 2026, linear networks). We found no paper that says or tests that training can lower this energy by raising the sensitivity.

## The claim under test

With internal precision $\rho$, linearised, the energy after inference is $F^*=\frac12 r^\top(I+JJ^\top/\rho)^{-1}r$. It falls when the error $r$ falls, **and also when the output gain $\lambda=\lambda_{\max}(JJ^\top)$ rises along $r$**. The reward for gain is large when $\rho\ll\lambda$ and vanishes when $\rho\gg\lambda$.

**Claim: standard PC raises its own output gain during training, and this destroys its learning signal. A precision that follows the gain keeps the signal.**

**Seen before writing this** (existing full runs, seed 0, logged every 200 steps). Median gain at step 200: BP 7.7e2; errors at $\rho=1000$ 8.8e2; gain-matched per prediction 6.2e3; errors at $\lambda/4$ without multipliers 6.8e4 (lr 1e-3); errors at $\lambda/16$ without multipliers 1.4e5; errors at $\rho=1$ with multipliers 2.3e5; standard PC 5.7e5. Standard PC's cosine to BP: 0.47 at step 1, 0.005 at step 200. So the *ordering* of the gains is known; its cause and timing are not.

## Runs

First 200 steps of the CIFAR-10 predictor ($L=20$), same initial weights, batches, learning rate ($3\times10^{-3}$ with warm-up) and optimiser for all arms of a seed.

| arm | relaxed | precision | multipliers | $T$ / $g$ |
|---|---|---|---|---|
| `bp` | | | | |
| `std` | states | 1 | no | 20 |
| `prec` | states | $\lambda/4$ per prediction | no | 20 / 12 |
| `err` | errors | 1 | no | 20 / 12 |
| `both` | errors | $\lambda/4$ per prediction | no | 20 / 12 |
| `hi` | errors | 1000 | no | 20 / 12 |
| `ours` | errors | $\lambda/4$ per prediction | yes | 10 / 4 |
| `rescue` | `std` up to step 100, then `ours` to step 200 | | | |

Order: transformer seed 0, the inference-budget test, transformer seed 1, then the ResNet seed 0 (`bp`, `std`, `both`, `ours`).

## Measurements (steps 0, 1, 2, 5, 10, 15, 20, 30, ..., 200; one fixed batch of 32 training images, 128 predictions)

1. Gain $\lambda$ (50 power iterations) and the precision used.
2. Cosine and size of the arm's weight update against BP's gradient at the same weights: whole network and per node.
3. **Gain push:** the cosine between an update and the direction in weight space that raises the mean $\log\lambda$ fastest. For the arm's own update, for BP's gradient at the same weights, and for the weight change actually made since the last measurement.
4. The update at the *end point* of inference: the linearised equilibrium, solved by conjugate gradients (its remaining residual is reported). It separates "wrong destination" from "too few steps". It is an approximation at low precision, where inference leaves the linear range (small-predictor test: cosine 0.999 to a long relaxation at $\rho=30$, 0.89 at $\rho=3$); the inference-budget test is the check without it.
5. Weight change per node since the start; loss.

*Inference-budget test* on `std` at steps 0, 20, 50, 100, 200: cosine to BP after $T=20$, 80, 320, 1280 state steps and 20, 80, 320 error steps, at $\rho=1$ and $\lambda/4$.

## Rules

All on transformer seed 0; seed 1 and the ResNet are reported as repeats with the same rules.

| question | yes if |
|---|---|
| **Q1. Does low precision raise the gain?** | at step 200 the gains of both `std` and `err` are at least 10 times `bp`'s, **and** `hi`'s is at most 3 times `bp`'s |
| **Q2. Is the update itself what pushes it up?** | for `err` and for `std`: the gain push of the arm's update is larger than that of BP's gradient at the same weights in at least 80% of the measurements from step 5 to 200 |
| **Q3. Is it the gain relative to the precision that destroys the signal?** | *at fixed weights* (the `std` models of steps 50, 100 and 200, errors relaxed for 20 steps): the cosine to BP is below 0.5 at $\rho=1$ and at least 0.9 at $\rho=\lambda/4$, at each of the three steps; **and** in `err` the rank correlation over the measurements between $\log(\lambda/\rho)$ and the cosine is at most $-0.8$ |
| **Q4. Which change keeps the signal?** | an arm keeps the signal if its median cosine to BP over steps 100-200 is at least 0.9, and loses it if below 0.5 |
| **Q5. Can a failed run be rescued?** | `rescue` has a median cosine of at least 0.9 over steps 110-200 |
| **Q6. Wrong destination or too few steps?** | in `std`, median over steps 50-200 of the cosine at the end point: at least 0.9 means only slow inference; below 0.5 means that even finished inference is wrong. Not decided where the conjugate-gradient residual exceeds 5%, or if 320 error steps at $\rho=1$ (budget test) fall on the other side of the same limits |

**What the paper may say.** The claim needs Q1, Q2 and Q3. If Q2 fails, the gain rises for another reason and the sentence "PC rewards gain" is dropped. If Q1 fails, the claim is dropped. Q4 decides whether precision alone, errors alone or both are needed; from the full runs we expect that only arms with both keep the signal. At step 0 the gain is already about 20 times the precision of `std` and `err`, so a healthy phase before the failure may not exist; Q3 therefore compares precisions at fixed weights instead of asking what came first.

**Limits.** Early training only, one dataset, one learning rate; the equilibrium formula is linear and `std` is far from equilibrium after 20 steps, so for `std` it is a motivation and Q2 is the test. A muPC-style baseline is not part of this study.

**Seen while testing the code, before any run of the study** (untrained predictors; one of 2 blocks, and the full one at steps 0 and 1): gain push of the update at $\rho=1$ and at $\lambda/4$ without multipliers +0.03 to +0.06, of BP's gradient about $-0.007$, of `ours` $-0.06$. The sign that Q2 expects was therefore already visible at the start of training.

## Amendment 1 (2026-12-29, after seed 0, before any result of seed 1 was opened)

Q1, Q2 and Q3 were not met on seed 0 (`failure_results.md`). The rules above stay and are applied to seed 1 and the ResNet as they are. Seed 1 was already running; only the names and sizes of its files had been seen.

**New statement, formed on seed 0:** *standard PC fails because its precision is far below the output gain, so that inference settles in the wrong place, and more inference does not repair it. Relaxing states slowly is a second, separate problem.*

It is tested on transformer seed 1 with these rules (seed 0 meets them all, which is how they were chosen):

| | rule | seed 0 |
|---|---|---|
| A1 more inference does not help at $\rho=1$ | budget test on `std` at steps 50, 100, 200: cosine below 0.2 with 20 **and** 1280 state steps, and with 320 error steps | 0.002-0.056 |
| A2 more inference does help states at $\rho=\lambda/4$ | same models, `prec`: the cosine with 320 steps exceeds that with 20 by at least 0.2 at each of the three steps | 0.32-0.39 |
| A3 the signal is safe while the gain is below the precision | in `hi`: cosine at least 0.95 at every measurement with $\lambda/\rho\le0.5$, and below 0.9 at every one with $\lambda/\rho\ge5$ | 0.993; 0.79 |
| A4 rescue | median cosine of `rescue` over steps 110-200 at least 0.9, and loss at step 200 within 10% of `bp`'s | 0.997; 3.5% |
| A5 early push towards gain (exploratory on seed 0) | mean over steps 5 and 10 of the cosine between the weights' actual change and the gain direction: above 0.05 in `std`, `err` and `both`, below 0 in `bp` and `hi` | 0.13, 0.20, 0.19; -0.04, -0.03 |

The new statement needs A1 and A3. The sentence "in the first steps, low-precision updates raise the gain" needs A5; it says nothing about later steps, where Q2 failed.

**Job.** The budget test for seed 1 had been left out of the job although Q3 needs it; it is queued after the ResNet.

**Proposed, not queued:** an arm `hi5` with errors at a fixed precision of $10^5$, no multipliers, seeds 0 and 1 (about 1 h each). If the statement is right it stays with BP for all 200 steps (gain at most 3 times BP's, cosine at least 0.99 at each measurement).

## Amendment 2 (2026-12-29, 11:50 IST)

Seen of seed 1 so far: two lines of the log of `both` (loss and gain at steps 80 and 90). Nothing else.

**`hi5` is approved and queued** (seeds 0 and 1, after the ResNet and the budget test). Rule, as in amendment 1: gain at step 200 at most 3 times BP's and cosine at least 0.99 at every measurement, on both seeds. Added before the run, so that it does not rest on the gain and the direction alone: loss at step 200 within 10% of `bp`'s.

**Correction to the reading of seed 0.** `hi` lost its signal at $\rho=1000$ *without* multipliers. The earlier full run at $\rho=1000$ *with* multipliers (same seed, learning rate, $T=20$, 12 power iterations) had cosine 1.000 and gain 875 at step 200, and ended at BP's error. So "a fixed precision cannot work because the gain catches up with it" is wrong as a general statement: it holds without multipliers. With them, 1000 was enough.

**Proposed, not queued: what the multipliers do.** Four arms, 200 steps, seeds 0 and 1, two of them already in the study:

| | without multipliers | with multipliers |
|---|---|---|
| $\rho=1000$, $T=20$ | `hi` | `him` (new) |
| $\rho=\lambda/4$, $T=10$ | `nomult` (new) | `ours` |

Read out: cosine and size of the update, loss, per-node cosine, gain. The multipliers help if, in both rows and on both seeds, the arm with them has the higher median cosine over steps 100-200 **and** the lower loss at step 200. For `him` seed 0 the outcome is known from the full run, so only seed 1 tests it.

Whether they matter for the trained predictor needs full runs: `ours` without multipliers for 25 epochs, seeds 0-2, against the three finished runs with them (clean error 0.1995, 0.1996, 0.1984). They help if all three runs without are worse than all three with.

## Amendment 3 (2027-01-01): gain-matched PC at 20 steps (`ours20`)

Asked for by the user, so that every table can show our method at 20 and at 10 inference steps. `ours20` is `ours` with $T=20$ and 12 power iterations, the values of all other arms. Transformer seeds 0 and 1, ResNet seed 0; same 200 steps and measurements.

**What it can show.** `both` and `ours20` differ only in the multipliers. Rule: "within the first 200 steps, the multipliers bring the update closer to BP's" if `ours20` has the higher median cosine over steps 100-200 **and** the lower loss at step 200 than `both` in all three pairs. If only one of the two holds in all three, only that one is stated. This says nothing about the final error.

**Known before:** `both` has median cosines 0.945, 0.941 and 0.815 and losses 0.159, 0.213 and 0.291; `ours` ($T=10$) 0.999, 0.998, 0.995 and 0.140, 0.128, 0.254; the finished 20-step training runs log a cosine of about 0.99 at step 200. So we expect the rule to be met. (The arms `nomult` and `him` stay dropped.)
