# Tier 4: deviation from the pre-registered joint gate (2026-12-17, user decision, before any tier-4 result)

Pre-registered: PC's encoder and predictor gradients must agree between GPU and CPU to relative 1e-3 with cosine > 0.9999
(gate_joint.py, one batch of 8 real images, seed-0 PC stage-A predictor).

Observed (A6000, commit de73aa9): BP gradients GPU vs CPU 1.5e-6 (pass); BP joint gradient = autodiff (cos 1.0000000);
PC encoder 1.7e-2 (cos 0.99985), PC predictor 7.7e-2 (cos 0.99705): FAIL.

Diagnostic (~/sens.py on the A6000, GPU only): relative change of the gradient under a relative input (context-feature)
perturbation eps, same device:

| predictor | rho median / max (per prediction) | eps 1e-7 | eps 1e-6 | eps 1e-5 | BP rule, eps 1e-7 |
|---|---|---|---|---|---|
| PC-trained (epc_alm_blk4 s0) | 2.2e4 / 7.9e5 | 8.4e-2 (cos 0.9965) | 3.8e-2 | 6.5e-2 | 1.2e-5 |
| BP-trained (bp s0)           | 61 / 101       | 1.8e-4 (cos 1.0000) | 7.6e-5 | 3.4e-4 | 2.5e-7 |

Reading: at PC's own trained predictor the per-prediction rho is so large that the T=20 relaxation is ill-conditioned:
a 1e-7 input change moves PC's gradient as much as GPU-vs-CPU rounding does.  The failure is sensitivity of PC's credit,
not a device fault (the stage-A gate's PC check at the BP-trained predictor passes at 2e-5).

Amended rule (user, 2026-12-17): PC passes if its GPU-vs-CPU difference is no larger than its own change under a 1e-7
input nudge on the same device (7.7e-2 <= 8.4e-2: pass).  Reported in the wiki and the paper's appendix, together with
the sensitivity itself (a finding about PC's credit at large rho).
