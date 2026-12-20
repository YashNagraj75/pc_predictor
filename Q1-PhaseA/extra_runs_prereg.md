# Extra runs, pre-registration (2026-12-20, before any result)

The user chose these two runs on the A6000 `a6000-2`. The job is `job_extra.sh`. Both runs reuse training code that has already been reviewed.

## 1. Tier-4 repair test: fully-BP arm `bp`, seeds 0, 1 and 2

**Setup.** Same as the repair test after amendment 1:
- the last 2 of 6 context-encoder blocks are re-initialised with key 1000 + seed;
- the targets come from the frozen intact V0 target encoder;
- 10 epochs, lr_enc 5e-4 for the re-initialised blocks and 0.1× that for the intact blocks, lr_pred 1e-3.

The only change is the starting predictor: the BP stage-A predictor of the same seed. BP trains both the predictor and the encoder. The run goes through `job_tier4r.sh` with `ARMS=bp`, `SEEDS="0 1 2"`, so it keeps that script's GPU gates, smoke test and damage check. The damage check reads the first listed arm's smoke start, because the damage is the same for all arms of a seed.

**Reading.** Descriptive only; no verdict rule.
- The repair $r^{\text{feat}}_{s}$ is the start feature MSE to V0's context features minus the end value, on 1000 test images.
- It is reported per seed, as a fraction of the damage, next to `bpfpc` and `pc` for the same seed. Those reports come from the earlier backup.
- The paired difference `bp − bpfpc` asks whether the starting predictor matters when BP is used throughout.
- The paired difference `pc − bp` is reported as a further secondary comparison: fully PC against fully BP, each from its own stage-A predictor.

**Also reported:** CKA with V0 at the end, held-out prediction error and the class probes.

## 2. ResNet predictor (depth 20): BP at lr 1e-2, 25 epochs, full split, seeds 0, 1 and 2

**Why.** In the tier-1 validation screen (P5, 5 epochs), the ResNet BP learning rate 1e-2 beat 3e-3 by 0.0067, so the ResNet BP baseline was under-tuned. The learning rate is chosen by that validation screen, not by test results.

**Reading.**
- The ResNet BP baseline becomes the mean clean test nmse of these three runs.
- The PC-vs-BP gap, (PC mean − BP mean) / BP mean, is recomputed against it, using the same gain-matched PC runs (`epc_alm_blk4_d20`, seeds 0, 1 and 2).
- The old lr 3e-3 baseline and gap are reported beside it.
- If lr 1e-2 turns out worse on test than 3e-3, it is still the baseline (chosen on validation), and both numbers are shown.
- The ResNet GPU gate (`job_stageA.sh gpugate 20`) runs first in the job, before anything long. It uses the same ResNet checkpoint as on md-lab (`bp_d20_lr1e-3_e25_full_s0`), copied over, and leaves a `gate20.ok` marker, so a relaunch skips it rather than gating on a newer checkpoint.
- **Success, part 1:** the three `bp_s*` reports exist and `job_tier4r.sh` reached its DONE line. Its own `fail=` flag means nothing for a bp-only run, because its summary needs `pcenc` and `bpfpc` runs.

**Not done:** seeds beyond 2, other learning rates and the PC-side runs (the user's choice, for cost).
