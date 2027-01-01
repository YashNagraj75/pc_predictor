# Second dataset and encoder: Tiny ImageNet, pre-registration (2026-12-22, before any result on this dataset)

The user approved this on 2026-12-22: Tiny ImageNet with its own encoder, 3 seeds of gain-matched PC and of BP, on md-lab. The job is `job_tiny.sh`.

**Question.** Does gain-matched PC train a JEPA predictor on a second dataset with a second encoder, with settings carried over from CIFAR-10?

## Data and encoder

- Tiny ImageNet: 200 classes, 64 x 64 pixels, 100,000 training images. The official validation set (10,000 images) is the test set. The predictor test uses 2,000 of them, as on CIFAR-10.
- Patch size 8, so the grid is 8 x 8 with 64 patches as on CIFAR-10. The masks, the predictor and the cost per step are the same.
- Encoder: the same ViT-Tiny and I-JEPA settings, trained for 150 epochs, i.e. 58,500 steps, the same number of steps as the CIFAR-10 encoder; 8 warm-up epochs.

**Encoder gate** (target encoder, full 10,000 test images; references: 3 random initialisations and raw pixels at 32 x 32):
- centred kNN at least 1.5 x the best reference;
- linear probe at least 1.5 x the best reference and at least 0.05 above it;
- effective rank at least 19.2, smallest over median feature s.d. at least 0.05, all finite.

(On CIFAR-10 the ratios were 1.55 for kNN and 1.8 for the linear probe. The CIFAR-10 floor of 0.55 has no meaning with 200 classes.)

If the gate fails, the encoder is trained once more from scratch for 300 epochs (15 warm-up). If that fails too, the job stops with no PC run, and the user decides about CIFAR-100. The number of attempts is reported.

## Predictor runs ($L=20$ transformer)

- 4,875 steps, as on CIFAR-10 (12.5 epochs here), 390 warm-up steps, batch 256 x 4 blocks, all other settings as on CIFAR-10.
- **BP learning rate:** chosen from $\{10^{-3}, 3\times10^{-3}, 10^{-2}\}$ by error on 5,000 held-out training images after a 975-step schedule. If $10^{-2}$ wins, it is used.
- **PC learning rate:** $3\times10^{-3}$, carried over from CIFAR-10 with no search. This asymmetry favours BP and is stated.
- **PC inference:** the paper's rule, $\rho=\max(1,\lambda/4)$ per prediction, multipliers, $T=20$. A smaller $T$ is considered only if the CIFAR-10 sweep (`extra2_prereg.md`, reading A3) says that the update is unchanged at that $T$ on all six trained checkpoints; the user then decides before launch.
- Stop rule as before: median per-tensor cosine to BP below 0.1 on at least 6 consecutive 200-step logs.
- Order: BP seeds 0-2, then PC seeds 0, 1, 2. Each run is retried once after a crash.

## Readings

Statistic: clean test nmse. $g_s$ is PC seed $s$'s error over the BP mean, minus 1; $\bar g$ is the mean over the 3 seeds. A seed **fails** if it diverges, is stopped by the rule or has $g_s\ge1$.

| condition, applied in order | reading |
|---|---|
| 2 or 3 seeds fail | "feasibility does not carry over to the second dataset" |
| 1 seed fails | "trains on two of three seeds; unreliable on the second dataset" |
| no seed fails and $\bar g\le0.20$ | "feasibility carries over, with a gap similar to CIFAR-10's (+11.9%)" |
| no seed fails and $\bar g>0.20$ | "PC trains on the second dataset, with a larger gap" |

**Also reported for every seed, with no verdict:** the gap; the number of collapses (median gain below 1 at a log after step 400); the peak gain and the median cosine to BP; the errors under corruption; the seed-to-seed s.d. against BP's.

**Compute check.** The job runs the existing GPU-against-CPU gradient gate first.

**Not done:** standard PC, the ablation arms, the path test and the ResNet on this dataset.

## Amendment 1 (2026-12-24, before any PC run at $T=10$ on this dataset)

**User decision:** the main PC runs on Tiny ImageNet use $T=10$ inference steps and $g=4$ power iterations, seeds 0-2. All else is as above ($\rho=\max(1,\lambda/4)$ per prediction, multipliers, lr $3\times10^{-3}$, stop rule, BP seeds 0-2 already done: 0.2437 / 0.2437 / 0.2436).

**Why, and what was known.** On CIFAR-10, $T=10$, $g=4$ gave 0.1995 / 0.1996 (seeds 0, 1; seed 2 running) against 0.1987 / 0.2245 / 0.2136 at $T=20$, $g=12$, with no collapse. Here, the $T=20$ seed 0 collapsed at about step 2000 (loss 0.45; 0.39 at step 3600, BP 0.13). The change was therefore made after seeing $T=20$ fail, and the paper says so. It also departs from the condition above: reading A3 said that the update changes at $T=10$.

**$T=20$.** Seed 0 is paused at its step-3900 checkpoint (exactly resumable) and finished after the runs below; it is reported with the original rule. Its seeds 1 and 2 are not run unless the user decides so; the original three-seed reading is then "not completed".

**Readings for $T=10$:** the table above, unchanged (fail: $g_s\ge1$, divergence or the stop rule; "similar gap": $\bar g\le0.20$).

**Collapse data.** The whole training state is kept every 10 steps. If a $T=10$ seed collapses (a log after step 400 with median gain below 1 or loss above 0.35), its snapshots are kept and studied by steps 2 and 3 of `collapse_prereg.md` (branch S then becomes $T=5$), and the CIFAR-10 replay is not started before the user decides. If none collapses, the snapshots are deleted and the CIFAR-10 seed 1 replay runs next.

## Amendment 2 (2027-01-01): $T=20$, seed 2

Asked for by the user, so that the 20-step setting has three seeds like the 10-step one. Settings as $T=20$ seeds 0 and 1 (12 power iterations, stop rule, snapshots every 10 steps, deleted if the run does not collapse). Known before: both earlier seeds collapsed and failed (0.7603, 0.9036).

**Reading.** With seed 2 the registered three-seed reading for $T=20$ is completed. Since two seeds have failed, "feasibility carries over" can no longer be reached at $T=20$, whatever seed 2 does; the paper gives all three values and the number of collapses. The main setting stays $T=10$.
