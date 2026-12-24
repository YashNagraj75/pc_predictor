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
