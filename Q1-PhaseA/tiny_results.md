# Tiny ImageNet: results at $T=10$, $g=4$ (2026-12-25)

Rules: `tiny_prereg.md`, amendment 1. Clean test nmse from `tiny_summary.py`; runs on the lab's A4000.

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| BP | 0.2437 | 0.2437 | 0.2436 | 0.2437 |
| gain-matched PC, $T=10$, $g=4$ | 0.2532 | 0.2497 | 0.2530 | 0.2520 |
| gap | +3.9% | +2.5% | +3.8% | +3.4% |

**Reading:** "feasibility carries over, with a gap similar to CIFAR-10's (+11.9%)" (mean gap $\le 0.20$, no failed seed). No collapse log. Centred kNN 0.0685 / 0.0690 / 0.0635 (BP 0.0680 / 0.0690 / 0.0655). Median cosine to BP 0.997 / 0.998 / 0.997; largest median gain 1.0e4 / 8.7e3 / 8.8e3.

$T=20$, $g=12$: seed 0 collapsed at about step 2000; paused at step 3900, to be finished. The original three-seed reading at $T=20$ is "not completed".

## $T=20$, $g=12$, seed 0: finished (2026-12-27)

Clean nmse 0.7603 (+212% over BP), centred kNN 0.007 (chance 0.005): failed. It collapsed at about step 2000 and never recovered; every log from step 2000 on counts as collapsed. Seeds 1 and 2 were not run, so the original three-seed reading at $T=20$ is "not completed".

## $T=20$, $g=12$, seed 1: finished (2026-12-29)

Clean nmse 0.9036 (+271% over BP), centred kNN 0.007 (chance 0.005): failed. Collapsed at step 2610 and never recovered (`collapse_results.md`). Both $T=20$ seeds that were run on Tiny ImageNet collapsed; seed 2 was not run.
