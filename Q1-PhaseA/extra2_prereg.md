# Follow-up runs, round 2: pre-registration (2026-12-22, before any result)

The user approved these three runs for md-lab (A4000) on 2026-12-22, after the novelty review of draft v4. The job is `job_extra2.sh`. They are follow-ups: no earlier verdict changes. All use the transformer predictor at $L=20$ (`--depth 10`), the frozen V0 encoder and CIFAR-10. All are reported whatever they show. An outcome that weakens a claim in the draft changes the draft.

Notation: $\rho$ precision, $\lambda$ output gain, $T$ inference steps, $\kappa = 1+\lambda/\rho$, "mult" = multipliers.

## A. Precision dial (`dial_sweep.py`, inference only, 1-2 h)

**Setting.** Errors relaxed. $\rho=\max(1,\lambda/k)$ per prediction, $k\in\{1/4,1,4,16,64\}$, mult on and off, $T\in\{5,10,20,40\}$; at $k=4$ also $T\in\{80,160\}$. Checkpoints: the 3 gain-matched finals, 3 BP finals (seeds 0-2) and, descriptively, the untrained seed-0 network. 4 fixed batches of 32 training images x 4 blocks, the same as in `rho_screen.py`.

**Measured.** (i) cosine of the whole weight update with BP's gradient; (ii) per prediction, the cosine of the stacked node errors $\rho(\varepsilon+u)$ with BP's node errors; (iii) cosine of the update with the $T=20$ update of the same $k$ and mult.

**Readings.**
1. *Bound.* Without mult, compare (ii) with $2\sqrt\kappa/(\kappa+1)$, where $\kappa$ uses each prediction's gain from 50 power iterations. A cell is one ($k$, $T$, checkpoint kind), kinds being gain-matched and BP finals.
   - at least 95% of predictions at or above the bound minus 0.01 in every cell: "the linear bound held on the trained nonlinear predictors".
   - otherwise: "the linear bound does not describe the trained predictors in these settings", and the failing cells are named.
2. *Does inference with mult converge to BP?* $k=4$, mult on, gain-matched finals, cosine (i).
   - mean over seeds at $T=160$ minus $T=20$ at least +0.02, and no seed lower by more than 0.02: "more inference steps move the update towards BP's gradient".
   - the mean at $T=160$ no higher than at $T=20$: "more steps do not bring it closer in practice", and the text on converged inference is qualified.
   - otherwise unclear.
3. *Shorter inference.* $k=4$, mult on. For $T=5$ and $T=10$: "at trained checkpoints the update is unchanged" if (iii) is at least 0.99 on each of the 6 trained checkpoints; otherwise "shorter inference changes the update". Neither is a claim about training.
4. *Dial shape.* Descriptive: (i) against $k$, with and without mult.

**Check.** The cells at $k=4$, $T=20$, mult on must be within 0.03 of the earlier screen (gain-matched 0.957 / 0.874 / 0.940; BP seed 0 0.996). If not, the sweep is not used until the difference is explained.

## B. Does the run that reproduces BP also lag? (`lag_followup.py`, inference only, under 1 h)

**Setting.** The path test of tier 1, unchanged (same paths, nodes 13-18, tolerance 0.05, step conversion). New models, one seed each: errors at $\rho=1000$; errors at $\rho=1$; states at $\lambda/4$. The median-rule arms and the $\lambda/16$ arm were already on the CKA plane; their matched steps are added.

**Statistic.** The median over the 6 middle nodes of the matched BP step (median over the 3 BP paths). For reference: gain-matched PC 57 / 45 / 35, BP with gradient noise 440, end of training 4875. BP finals of seeds 0-2 are also placed, each on the paths of the other two seeds.

**Reading** for $\rho=1000$ (update cosine 1.000 with BP):
- at least 195 (one epoch): "a run with BP's gradient does not lag": the negative control passes.
- at most 100: "a run with BP's gradient lags too": the measure picks up something other than PC's credit, and the lag claim is withdrawn.
- between: inconclusive, and said so next to the claim.

The other arms are descriptive.

**Check.** Recomputing gain-matched seed 0 from the stored states must reproduce its tier-1 CKA values within 0.001.

## C. Fixed $\rho=100$ in training (about 20 h)

**Question.** Does a fixed precision fail once the gain outgrows it? In the $\rho=1000$ run the gain never did.

**Setting.** `epc_alm_rfix --fixed-rho 100`, seed 0, lr $3\times10^{-3}$ (no search), 25 epochs, mult on, $T=20$, the existing stop rule (median per-tensor cosine below 0.1 on at least 6 consecutive 200-step logs). Why 100: the gain of the BP-like $\rho=1000$ run peaked at 875 and ended at 291, so 100 is below it from early on, while BP checkpoints still give a cosine of 0.999 at $\rho=100$.

**Statistics.** Clean test nmse $v$; median gain $\lambda$ at the 200-step logs; share $s$ of those logs (step 200 on) with $\rho<\lambda/4$, i.e. $\lambda>400$.

**Reading, applied in order:**

| condition | reading |
|---|---|
| diverged, stop rule, or $v\ge0.25$; and $\lambda>1000$ at 3 or more consecutive logs that start before the first collapse log ($\lambda<1$ or loss > 0.35 after step 400) | "a fixed precision failed after the gain outgrew it" |
| diverged, stop rule, or $v\ge0.25$; otherwise | "training failed, not explained by the gain outgrowing the precision" |
| $v\le0.2253$ and $s\ge0.30$ | "training succeeded with the precision below a quarter of the gain for much of the run: keeping up is not needed", and the draft's condition is rewritten |
| $v\le0.2253$ and $s<0.30$ | "uninformative about tracking: the gain stayed near the fixed precision" |
| $0.2253<v<0.25$ | "partly degraded; inconclusive" |

0.2253 is gain-matched PC's mean plus one s.d., as in decision D1. The cosine to BP is reported. One seed; the learning rate was not searched. After training, the path test of part B is applied to this run, descriptively.

**Not done:** more seeds, other fixed values, learning-rate searches.
