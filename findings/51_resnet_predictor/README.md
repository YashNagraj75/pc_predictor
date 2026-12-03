# 51 — Conv ResNet predictor, PC vs BP (controlled cross-architecture experiment, 2026-12-02)

plan_resnet_predictor.md; code commit 7b45d6a (resnet_pred.py; 3 reviewers); A4000 tmux job `_jobs/resnet`, 22 final runs, 0 diverged.
Same frozen V0 encoder, masks, targets, corruptions, lr selection {3e-4,1e-3,3e-3}, 25 epochs, T 20, gain-matched precision as the
transformer. 20 and 12 residual blocks (= the transformer's 20 / 12 PC nodes, parameters within 1%). Every arm selected lr 3e-3.
GPU-vs-CPU gate rel ~3e-7; test_resnet.py all pass (conv == lax.conv, transformer gradients bit-identical to 5e9ab14, ePC -> BP at large rho).

| blocks | model | seeds | clean | noise (clean-fitted alpha) | noise (direction only) | kNN |
|---|---|---|---|---|---|---|
| 20 | BP | 5 | 0.2540 ± 0.0002 | 1.073 ± 0.025 | 0.813 ± 0.008 | 0.538 |
| 20 | gain-matched ePC | 3 | 0.332 ± 0.013 (+30.7%) | 0.866 ± 0.032 (-19.3%) | 0.769 ± 0.011 (-5.4%) | 0.537 |
| 20 | standard PC | 1 | 0.561 (2.2x) | 0.862 | 0.786 | 0.489 |
| 12 | BP | 5 | 0.2636 ± 0.0002 | 1.048 ± 0.034 | 0.807 ± 0.010 | 0.542 |
| 12 | gain-matched ePC | 1 | 0.349 (+32.5%) | 0.889 (-15.1%) | 0.795 (-1.4%) | 0.539 |
| 12 | standard PC | 1 | 0.745 (2.8x) | 0.979 | 0.864 | 0.509 |

Every ePC seed is below every BP seed under noise (both metrics) at 20 blocks, and below BP at all three lrs (BP lr 3e-4: 0.938).
The ResNet is a weaker predictor than the transformer (BP 0.254 vs 0.190); only within-architecture gaps are compared.
