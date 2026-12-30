# Standard PC baseline: results (rules: `spc_seeds_prereg.md`)

## Step 0 and 1 (2026-12-30)

Start-up check: loss and cosine to BP at step 1 equal those of the finished seed 0 runs exactly, both networks.

Validation error after 5 epochs, seed 0:

| learning rate | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|
| transformer | 0.8989 | 0.9048 | 0.8283 | **0.7849** |
| ResNet | 0.7053 | 0.7374 | 0.6676 | **0.5714** |

1e-2 wins on both networks (5% and 14% lower), and is again the highest rate tried. The learning signal is lost all the same: cosine to BP from step 200 on at most 0.023 (transformer) and 0.087 (ResNet). By the rules, both networks get a full run at 1e-2.
