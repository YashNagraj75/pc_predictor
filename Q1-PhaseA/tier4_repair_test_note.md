# Method - Tier-4 repair test

Pre-registration, fixed 2026-12-17 **before any result**. Code: `Q1-PhaseA/job_tier4r.sh` and `Q1-PhaseA/train_joint.py`, commit `afbc7ef`. This follows [[Method - Tier-4 joint encoder fine-tune]].

## Why

The plain joint fine-tune was uninformative. BP's own credit moved the converged V0 encoder by only +0.0015 in linear-probe accuracy, so there was nothing for PC's credit to do better or worse.

Here the encoder is **damaged first**. Each credit rule then has a measurable amount to repair.

## Set-up (the user's choices plus three Sonnet reviews)

- **Start point:** the V0 encoders. The **last 2 of the 6 context-encoder blocks** are re-initialised with key $1000 + \text{seed}$. The damage is identical across the arms of a seed.
- **Targets:** from the **frozen, intact V0 target encoder** throughout ($m = 1$).
- **Learning rates:**
  - re-initialised blocks: $5\times10^{-4}$;
  - intact encoder parameters: $0.1\times$ that;
  - predictor: $10^{-3}$.
- **Schedule:** 10 epochs, 1 warm-up epoch, cosine decay.
- **Arms.** All start from the PC stage-A predictor:

  | arm | rule that trains the predictor | credit sent to the encoder |
  |---|---|---|
  | `bpfpc` | BP | BP |
  | `pcenc` | BP | **PC** |
  | `pc` | PC | PC |
  | `bp` (optional) | BP, from the BP predictor | BP |

  Between `pcenc` and `bpfpc`, **only the credit sent to the encoder differs**.
- **Order:**
  - phase 1: `bpfpc` and `pcenc`, for seeds 0, 1 (and 2);
  - phase 2: `pc`, for the same seeds.

  The deciding comparison is complete after phase 1 with seeds 0 and 1.

## Reading

**Repair.** For arm $X$ and seed $s$:

$$r_{X,s} = \text{probe}_{\text{lin}}(\text{context enc. after}) - \text{probe}_{\text{lin}}(\text{damaged context enc. before})$$

Both probes use the same code on the full 10k test set.

**Tolerance.**

$$\text{tol} = \max\big(0.01,\ \text{largest within-arm seed spread of } r \text{ over } \texttt{pcenc}, \texttt{bpfpc}\big)$$

**Damage check** (on the smoke slices). V0's context probe minus the damaged encoder's probe must be $\ge 0.03$. Otherwise the job stops and the next step is to damage 3–4 blocks.

**Early stop.** If $r_{\texttt{bpfpc},0} < 0.01$, no PC-credit run is made. The reading is then: "uninformative: the damage is not repaired by BP's credit in 10 epochs".

**Informative only if** $\overline{r}_{\texttt{bpfpc}} > \text{tol}$.

**Deciding comparison.** Per seed, $\Delta_s = r_{\texttt{pcenc},s} - r_{\texttt{bpfpc},s}$:

| condition | verdict |
|---|---|
| $\bar\Delta > \text{tol}$ and every $\Delta_s > 0$ | PC's credit repairs the encoder more than BP's |
| $\lvert\bar\Delta\rvert \le \text{tol}$ | no difference larger than tol was detected |
| $\bar\Delta < -\text{tol}$ and every $\Delta_s < 0$ | PC's credit repairs the encoder less than BP's (with the fraction of BP's repair it achieves) |
| otherwise | mixed across seeds |

A diverged or collapsed `pcenc` seed reads as "PC's credit destabilises the encoder during repair". Collapse means the context encoder's effective rank falls below $\max(2,\ 0.2\times$ its start value$)$ after step 1000.

**Secondary (same rules, not deciding):**
- `pc` vs `bpfpc`;
- `pc` vs `pcenc` (the predictor's own learning rule);
- centred kNN instead of the linear probe.

**Reported:**
- the raw paired differences;
- the fraction of the damage repaired, $(\text{end}-\text{start})/(\text{V0}-\text{start})$;
- feature MSE to V0's context features;
- encoder and predictor displacement;
- PC-vs-BP credit alignment at the damaged start and through training;
- the suite run with the intact V0 context encoder.

## Amendment 1 (2026-12-17, ~15:50 UTC; user decision before any training run)

This amendment replaces the probe-based measure above. It is commit `4521c11`.

**What the smoke tests showed** (only the damaged start, before any comparison):

| context encoder | linear probe | centred kNN | feature MSE to V0 (÷ V0's feature variance) |
|---|---|---|---|
| intact V0 | 0.672 | 0.595 | 0 |
| last 2 blocks re-initialised | 0.704 | 0.589 | 2.56 |

Re-initialising the last 2 blocks leaves the class probes unchanged. The residual stream carries block 4's class information straight through the random blocks. The features themselves, however, move far from V0's. The pre-registered damage check (probe drop ≥ 0.03) therefore stopped the job.

The training objective uses frozen V0 targets and a predictor trained on V0's context features. It is lowest when the damaged encoder reproduces V0's context features, so **repair is now measured there**:

$$r^{\text{feat}}_{X,s} = \text{MSE}_{\text{start}} - \text{MSE}_{\text{end}}$$

Both MSEs are taken between the context features and V0's context features on 1000 test images, normalised by V0's feature variance.

- **Deciding comparison:** `pcenc` vs `bpfpc`, with the same verdict table as above, applied to $r^{\text{feat}}$.
- **Tolerance:**

  $$\text{tol} = \max\big(0.05 \times |\text{mean } r^{\text{feat}} \text{ of } \texttt{bpfpc}|,\ \text{largest within-arm seed spread}\big)$$

- **Damage check:** feature MSE at the damaged start must be ≥ 0.5. The smoke test gave 2.56, so it passes.
- **Early stop:** if `bpfpc` seed 0 repairs less than 10% of the feature damage, no PC-credit run is made.
- **Second measure, not deciding:** held-out prediction error (clean nmse) against the V0 targets, same table, tol floor 0.002.
- **Class probes:** reported only, as a check that class information is kept.

Smoke-test speeds on the A6000, which overstate a little because one of the 3 steps includes logging:

| arm | speed |
|---|---|
| `bpfpc` | 2.67 s/step |
| `pcenc` | 13.3 s/step (~7.2 h per run) |
| `pc` | 13.7 s/step (~7.4 h per run) |

At the damaged start, PC's credit to the encoder has cosine 0.994 with BP's and norm ratio 1.07.

## Gates

- **Stage-A GPU gate:** as before.
- **Joint gate:** BP must be exact (cos > 0.9999 and norm ratio within $10^{-3}$ of $\nabla$`loss_fn`; GPU vs CPU rel < $10^{-4}$).
- **PC under the recorded deviation:** PC is only required to be sane (GPU vs CPU rel < 0.2 and cos > 0.99), as recorded in [[Method - Tier-4 joint encoder fine-tune]].

## Cost (estimate; the smoke measures it)

| run | cost |
|---|---|
| BP run (A6000, measured in tier 4) | ~0.7 h |
| PC-credit run | ~5–8 h (A4000: 14.6 s/step for the PC predictor alone; not yet measured on an A6000) |
| phase 1, seeds 0–1 | ~11–17 h |
| `pc` arm, per seed | another ~5–8 h |

The smoke logs s/step and the projected hours for each arm.

## Results (all 9 runs, finished 2026-12-19 00:18 UTC; backup `YashNagraj75/pc_predictor-runs`, folder `a6000-2-tier4r-s2pc/`)

| arm | feature repair, seeds 0 / 1 / 2 | CKA with V0 at end | held-out prediction error |
|---|---|---|---|
| `bpfpc` (BP predictor rule, BP's credit) | +44% / +48% / +29% | 0.894 / 0.904 / 0.885 | 0.218 / 0.273 / 0.232 |
| `pc` (PC predictor rule, PC's credit) | +34% / −54% / +35% | 0.890 / 0.871 / 0.882 | 0.225 / 0.386 / 0.266 |
| `pcenc` (BP predictor rule, PC's credit) | −211% / −138% / −212% | 0.809 / 0.844 / 0.779 | 0.224 / 0.289 / 0.250 |

Repair = (start − end) / start of the feature MSE to V0's context features. `pc` seed 1 became unstable between steps 400 and 1,500: the loss rose 0.18 → 0.45, CKA with V0 fell to 0.62 and the effective rank to 20. It partly recovered by step 1,800. The collapse rule (rank below 7.4) did not fire.

**Pre-registered readings (rule as coded, 3 seeds):**
- `pcenc` vs `bpfpc`: "uninformative: BP's own repair is within tol". Paired Δ = −6.55, −4.75, −6.13; tol 1.88.
- `pc` vs `bpfpc`: "uninformative". Δ = −0.25, −2.59, +0.16; tol 2.26.
- `pc` vs `pcenc`: "pc repairs the encoder more than pcenc". Δ = +6.30, +2.16, +6.29.

"Uninformative" fires because tol includes PC's within-arm seed spread, which exceeds BP's mean repair (1.18); BP itself repairs on every seed. The rule is left unchanged and is reported as it stands, next to the raw paired differences.

## Amendment 2 (2026-12-19; user decision, made AFTER seeing all results)

For the paper, the headline comparison becomes **`pc` vs `bpfpc`**: both arms start from the same PC stage-A predictor, use the same damage and the same batches, and differ only in the learning rule used throughout.

The pre-registered deciding comparison (`pcenc` vs `bpfpc`) is reported as a **secondary result, not dropped**. It shows that PC's credit is not a drop-in replacement for BP's gradient. It has cosine ≈ 0.997 with BP's gradient, yet it drives the encoder away from V0 on every seed when the predictor learns by BP. It helps only when the predictor is also trained by PC.

The paper must state that this change of emphasis was made after the results, and must report both rules' outcomes and the raw paired differences. A fully separate BP arm (`bp`, from the BP stage-A predictor) was not run.
