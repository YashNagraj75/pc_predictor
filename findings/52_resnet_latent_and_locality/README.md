# 52 — ResNet latent analysis + gradient-mass locality for both architectures (2026-12-03)

Commit f9a12a7 (3 reviewers), A4000 tmux job `_jobs/latent_rn`: GPU gates d20/d12 pass, test_latent_vit + test_gradloc all pass,
latent_vit.py ARCH=resnet on all 18 ResNet models (every trained model reproduces its report), output checks PASS, then gradloc.py
on all 42 models of both architectures (16 Rademacher probes; estimator within 1% of the dense Jacobian in tests).

Pre-registered questions, transformer (findings/48-49) vs ResNet (20 blocks, 3 ePC seeds vs 5 BP seeds):
| question | transformer | ResNet | verdict |
|---|---|---|---|
| standard PC starved | 3.7x BP; hidden CKA to init 0.97-1.00 | 2.2x / 2.8x; CKA to init 0.95-1.00 at nodes 1-17 | replicates |
| ePC close to BP | +11.9% (5-18%) | +31-33% | larger gap |
| lower noise error | -13%, every seed | -19%, every seed and every BP lr | replicates |
| moves less along noise / larger worst case | 0.69-0.75 vs 0.79; 2.4-3.4 vs 1.6 | 0.58-0.62 vs 0.73-0.75; 2.0-2.1 vs 1.37-1.39 | replicates |
| less reliance on nearby context (near-minus-random removal) | 0.21-0.23 vs 0.28-0.31 | 0.09-0.11 vs 0.09-0.12 (d12, 1 seed: 0.08 vs 0.10-0.12) | does NOT replicate at 20 blocks |
| less local (gradient-mass locality ratio; higher = less local) | ePC 0.576/0.639/0.604 vs BP 0.574-0.576 (seed 0 = BP) | ePC 0.527-0.557 vs BP 0.516-0.520, every seed | replicates in the ResNet; 2 of 3 transformer seeds |
| extra error in the finest target directions | finest band (5% of variance) holds 28-38% of PC's extra error | 1-2%; extra error in the 30%/15% bands (42% / 33-35%) | does NOT replicate (BP itself fails on the finest band: err/var 1.04) |
| middle layers diverge from BP | CKA 0.65-0.77 vs 0.98 | 0.50-0.78 vs 0.93-0.96 | replicates |
| ePC seeds agree with each other | 0.86-0.98 | s0-s1 0.91-0.94; s2 vs others 0.55-0.72 | mixed |
| same kNN class information | yes | yes | replicates |

Caveats: gradient locality of the untrained ResNet is 0.507 (convs are local by construction; GroupNorm couples all positions), so
ResNet locality is read relative to its own BP and init rows. Attention locality (findings/49) said 'every seed' for the transformer;
the gradient measure agrees on 2 of 3 seeds. Single seed at 12 blocks.
