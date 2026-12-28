# Why does gain-matched PC collapse? Plan (2026-12-24, before the replay)

User request 2026-12-24: find the cause of the collapses. This is an exploratory study; the rules below fix in advance what counts as evidence.

**Known.** With $T=20$, $g=12$ and multipliers, the transformer predictor collapsed on CIFAR-10 seed 1 (healthy at the step-1200 log, collapsed at the step-1400 log) and on Tiny ImageNet seed 0 (loss 0.12 at step 1800, 0.45 at step 2000, still 0.39 at step 3600). In two models that ended collapsed, the hidden states were large (token size about 1e6 and 250, against about 1 under BP) and mostly shared by all tokens. None of the five finished runs at $T=10$ or $T=5$ collapsed. Unknown: whether the growth of the states causes the collapse or follows it.

**Step 1, replay.** CIFAR-10 seed 1 on the machine that made the original run (RTX A4000), same settings, to step 1450, with the whole training state saved every 10 steps from step 1180 (`--watch-from`). The saving does not change training (checked on CPU).
- The replay is *exact* if loss, cosine and median gain at steps 1, 200, ..., 1200 equal the original log to every printed digit.
- It *collapses* if a log or snapshot has loss > 0.35.
- No collapse: one more attempt is a new decision for the user.

**Step 2, order of events** (from the snapshots, no training). For each snapshot: training loss, output gain, token size and shared part at every node, PC's update against BP's (cosine, size, by node), the largest multiplier and error, and whether the power iterations underestimate the gain. Onset = the first snapshot with loss more than 1.5 times BP-like level at the same batch. A quantity *leads* if it leaves the range that it had over steps 1180-1230 at least one snapshot before the loss does.

**Step 3, what prevents it.** Branches from one snapshot 30-50 steps before the onset, all with the same data order, run to 100 steps past the original onset:

| branch | change |
|---|---|
| control | none; must collapse again |
| M | no multipliers |
| S | $T=10$, $g=4$ |
| G | gain estimate with 100 power iterations ($T=20$) |
| L | learning rate x 0.3 |
| B | BP's gradient |

A branch *prevents* the collapse if its loss never exceeds 0.35. A single prevented collapse is evidence about this event, not a proof of the general cause; a cause is claimed only if the quantity it acts on also leads in step 2, and the paper says that it rests on one event.

**Not decided here:** a remedy run from scratch.

## Amendment 1 (2026-12-27, before the run below)

The CIFAR-10 seed 1 replay was not exact and did not collapse (`collapse_results.md`). User decision: look for a collapse in a new run, Tiny ImageNet seed 1 at $T=20$, $g=12$, on the lab's A4000, with the whole training state kept every 10 steps from step 10 (job `job_tiny20s1.sh`). Settings, stop rule and data order are those of `tiny_prereg.md`.

**Known when this was written:** at $T=20$ the transformer collapsed on CIFAR-10 seed 1 (not in its replay) and on Tiny ImageNet seed 0 (final nmse 0.7603), and not on CIFAR-10 seeds 0 and 2; at $T=10$ (six seeds) and $T=5$ (three seeds) it never collapsed. The replay suggests that rounding-level differences decide the outcome, so this seed may well stay healthy.

**The run is always finished** and reported as the second $T=20$ seed on Tiny ImageNet, whatever it does.

- **It collapses** (a log or snapshot with loss > 0.35 after step 400, or median gain < 1): the snapshots are kept, and steps 2 and 3 above are done on them. The onset is the first snapshot with loss more than 1.5 times that of the BP run of the same seed at the same step (the same batch). The reference window for "leads" is the 50 steps that end 200 steps before the onset. Branches start 30-50 steps before the onset and run to 100 steps past it. The control must collapse again; if it does not, the branches cannot show what prevents a collapse, and only step 2 is reported.
- **It does not collapse:** the snapshots are deleted, no further attempt is made unless the user decides so, and the paper reports the counts and says that the cause is unknown.

## Amendment 2 (2026-12-28, after part of step 2, before any branch)

**The run collapsed.** Loss 0.145 at step 2600 and 0.448 at step 2610; it stays there. It also had a passing rise (0.231 at step 2200, BP 0.141; back to normal by step 2400).

**Seen in step 2 so far** (snapshots 2000, 2200, 2400, 2600-2800; one fixed batch of 64 images, 256 predictions). For most predictions the relaxation is normal, but the largest movement of the relaxed states, relative to the states' own size, grows: 0.15 (step 2000), 0.35 (2200), 3.4 (2400), 34 (2600). The share of PC's summed squared signal that comes from the single strongest prediction grows from 4% to 23%, and the cosine to BP falls from 0.96 to 0.75. The hidden states are still moderate at step 2600 (mean squared entry 10) and jump to 7e3 by step 2610. The 12 power iterations find at least 79% of the gain before the collapse.

**Hypothesis (formed after seeing this).** Relaxation fails for a few predictions; their wrong signal is large and unlimited, and one or a few such updates break the network.

**Changes to step 3.**
- The registered onset rule (1.5 times BP's loss) is first met by the passing rise. The branches therefore use the lasting collapse: start at step 2570, 40 steps before the first collapsed snapshot, and run to step 2710.
- BP's loss is logged only every 200 steps, so between logs the loss of the finished BP model on the same batch is the reference.
- **New branch C:** predictions whose relaxed states moved by more than their own size at some node are left out of the update; everything else is unchanged. It tests the hypothesis directly. If fewer than 1% of the predictions are left out and the collapse is prevented, the paper may say that failed relaxations of a few predictions caused this collapse.
- Every branch logs at each step the size of its update against BP's, the cosine, the largest movement and the number of predictions that moved by more than their size.
- Order: control, C, S, B, M, L, G (the slowest). The rules are unchanged: a branch prevents the collapse if its loss never exceeds 0.35, and nothing is concluded from the branches unless the control collapses again.
- The collapsed run is paused for the branches and then resumed from its latest snapshot.
