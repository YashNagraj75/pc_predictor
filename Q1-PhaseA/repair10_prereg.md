# Encoder repair test at 10 inference steps: pre-registration (2026-12-24, before any such run)

User OK 2026-12-24. Job: `job_tier4r10.sh` on the lab's RTX A4000. It repeats the repair test of `job_tier4r.sh` with $T=10$ inference steps and $g=4$ power iterations in place of $T=20$, $g=12$.

**Why.** 10 steps becomes the paper's main setting (user decision 2026-12-24, made after the $T=20$ runs had collapsed on one CIFAR-10 seed and on Tiny ImageNet seed 0). The repair result in the paper still comes from $T=20$.

**Question.** With 10 steps, does PC's error signal repair the damaged encoder on every seed, and how does it compare with BP?

**Set-up.** As before: V0 encoders, last 2 of 6 context-encoder blocks re-initialised (key 1000 + seed), frozen intact V0 targets, 10 epochs (1950 steps), encoder learning rate $5\times10^{-4}$ (0.1 x for the intact parameters), predictor learning rate $10^{-3}$. Seeds 0-2. Both arms of a seed start from that seed's $T=10$, $g=4$ gain-matched PC predictor and see the same damage and batches.

| arm | rule for the predictor | credit sent to the encoder |
|---|---|---|
| `bpfpc` | BP | BP |
| `pc` | PC ($T=10$, $g=4$) | PC ($T=10$, $g=4$) |

Order: `bpfpc` then `pc`, seed by seed.

**Seen before writing this.** At $T=20$, repair (share of the feature damage removed) was +44 / +48 / +29% for `bpfpc` and +34 / -54 / +35% for `pc`; `pc` seed 1 became unstable (loss 0.45 at step 600). The $T=10$ predictors have clean errors 0.1995 / 0.1996 (seeds 0, 1; seed 2 still training).

**Measure.** $f = (\text{start}-\text{end})/\text{start}$ of the feature error to V0's context features (1000 test images, normalised by V0's feature variance).

**Unstable seed:** diverged, or loss $>0.35$ at any log after step 200 (logs every 50 steps). At $T=20$ this rule flags `pc` seed 1 only.

**Readings, applied in order** (all three seeds of both arms needed; otherwise "incomplete"). $\Delta$ = mean over seeds of $f_{pc}-f_{bpfpc}$; tol = max(0.05, largest minus smallest $f_{bpfpc}$).

| condition | reading |
|---|---|
| a `bpfpc` seed is unstable or has $f<0.10$ | "uninformative: BP does not repair the encoder reliably here" |
| $n\ge1$ `pc` seeds unstable | "PC's repair is still unstable at 10 steps ($n$ of 3 seeds)" |
| a stable `pc` seed has $f\le0$ | "PC does not repair the encoder on every seed" |
| $\lvert\Delta\rvert\le$ tol | "PC repairs the encoder on every seed; no difference from BP larger than BP's own seed spread" |
| $\Delta<-$tol | "PC repairs the encoder on every seed, but less than BP" |
| $\Delta>$ tol | "PC repairs the encoder on every seed, and more than BP" |

**Also reported, no verdict:** every $f$ and paired difference; held-out prediction error; linear CKA with V0; class probes; effective rank; cosine of PC's and BP's credit to the encoder; the $T=20$ results next to these.

**Limits.** Three seeds and a tolerance as wide as BP's spread (19 points at $T=20$): "no difference" would not mean "equal". $T$ and $g$ change together, and the starting predictors differ from those at $T=20$, so a better result cannot be assigned to one of these. At fewer steps PC's update is closer to BP's.

**Differences in the code.** Logs every 50 steps instead of 200; the old collapse rule (effective rank) is still read every 200 steps. `pc` keeps its whole training state every 10 steps; it is deleted if the seed is stable and kept for the collapse study if not. Neither changes the training.

**Not done:** the arm `pcenc` (BP trains the predictor, PC trains the encoder), which was the deciding arm of the first registration, stays at $T=20$; and BP from the BP-trained predictor, which has no $T$.

**Paper.** Whatever the outcome, the paper reports the $T=20$ results of this test as well.
