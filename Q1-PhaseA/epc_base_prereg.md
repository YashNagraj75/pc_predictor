# The original ePC as a second baseline (2026-12-29, before any of these runs)

Asked for by the user on 2026-12-29. Our method starts from ePC (errors as the free variables) and adds a gain-matched precision and multipliers. This baseline is ePC without the two additions: errors, $\rho=1$, no multipliers (arm `epc_r1`), $T=20$, step size from 12 power iterations.

**Known before:** in the first 200 steps this arm lost BP's direction on seeds 0 and 1 (`err` in `failure_results.md`: median cosine 0.011 and 0.009). With multipliers added at $\rho=1$, one full run ended at 0.6779. We therefore expect it to fail.

**Runs** (`job_epc_base.sh`, after the standard PC runs): transformer, 10 blocks, CIFAR-10, learning rate $3\times10^{-3}$, 25 epochs, `full` split, seeds 0, 1, 2, otherwise as all other arms. No early stopping. All three seeds run whatever seed 0 gives.

**Rules** (clean test error; BP's mean 0.1897, ours at $T=10$ 0.1995, 0.1996, 0.1984)

- "The original ePC fails here" if all three seeds are at least twice BP's mean ($\ge0.379$). A diverged run counts as failed and is named.
- "It trains, but worse than ours" if the three seeds are below 0.379 and all worse than our worst seed.
- Otherwise the claim that the gain-matched precision is needed is dropped from the paper for full training.
- All seeds are reported.

**Limits.** One network, one dataset. The learning rate is the common one of all arms and was not tuned for this arm; the authors' own optimiser and inference settings are not reproduced, so the paper calls it "ePC with unit precision in our setting".
