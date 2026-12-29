# Standard PC as the baseline: seeds 1 and 2, and a higher learning rate (2026-12-29, before any of these runs)

Asked for by the user on 2026-12-29. Standard PC (`spc_u1`: states, $\rho=1$, no multipliers, 20 steps) has one full run per network: clean nmse 0.7003 (transformer, 10 blocks) and 0.5613 (ResNet, 20 blocks). Our method and BP have three.

## Runs, in this order (A4000; `job_spc_seeds.sh`)

0. Check: 3 steps of seed 0 with today's code must give the loss of the finished seed 0 run at step 1 (relative difference at most $10^{-3}$) and its update's cosine to BP (within 0.01); else stop.
1. Learning rate $10^{-2}$, seed 0, 5 epochs, `val` split, both networks: the missing upper point of the earlier screens (3e-4 / 1e-3 / 3e-3: transformer 0.8989 / 0.9048 / 0.8283, ResNet 0.7053 / 0.7374 / 0.6676). BP's grid already goes to $10^{-2}$.
2. Seeds 1 and 2 at $3\times10^{-3}$, 25 epochs, `full` split, all other settings as seed 0: transformer s1, ResNet s1, transformer s2, ResNet s2.
3. Only for a network where $10^{-2}$ has the lower validation error in step 1: one full run at $10^{-2}$, seed 0. One seed only, as the user decided.

## Rules

- **"Standard PC fails"** is written for a network if all three seeds at $3\times10^{-3}$ have a clean error of at least twice BP's mean (transformer $\ge0.379$, ResNet $\ge0.499$). A diverged run counts as failed and is named.
- The table gives mean and s.d. over the three seeds at $3\times10^{-3}$, the rate at which all methods are compared.
- If step 3 ran and its error is below the lowest of the three seeds, it is given beside them, as one seed, and every "x times lower than standard PC" is computed from it, not from the three seeds. If it is below twice BP's error, "fails" is dropped for that network until the seeds are repeated at $10^{-2}$.
- All results are reported, whatever they show.

## Dropped by the user on the same day

The runs of our method without multipliers (`nomult`, `him` and the three full runs proposed in `failure_prereg.md`, amendment 2). The multipliers are then part of the method, as a design choice: the paper makes its claims for the method as a whole and does not say that the multipliers improve the final error, for which the finished single-seed runs (0.2021 with, 0.2059 without) give no evidence. Those runs stay in the appendix table.
