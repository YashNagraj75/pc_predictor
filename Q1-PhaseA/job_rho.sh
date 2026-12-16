#!/usr/bin/env bash
# Precision (rho) ablation with pre-registered branching (2026-12-16; wiki: Method - Precision rho ablation, readings fixed
# before any result).  bash job_rho.sh <root> <jobdir>        Transformer predictor, depth 10, frozen V0 encoder, CIFAR-10.
#   0 GPU gate + smoke of the 4 new arms (fatal)
#   1 E1 (epc_alm_r1: ePC + multipliers, rho = 1): 5-epoch lr selection at {1e-3, 3e-3, 1e-2} (+3e-4 if 1e-3 wins);
#     fairness control: E7 (epc_alm_blk4) 5-epoch at lr 1e-2 (E7 was only selected over {3e-4, 1e-3, 3e-3})
#   2 E1 seed 0, 25 epochs, with the stop rule (median per-leaf credit cosine to BP < 0.1 for 1000 consecutive steps)
#   3 decision D1 on E1 seed 0 against E7's three seeds (mean m, sample sd s, read from their reports):
#       FAIL  stop rule fired, diverged, or test nmse >= 0.30  -> E3 (epc_alm_r1e3, fixed rho = 1e3): selection, seeds 0-1;
#                                                                then S2 (spc_alm_blk4): selection at {1e-3, 3e-3}, seed 0
#       SAME  test nmse <= m + s                              -> E1 seeds 1-2; then E2 (epc_r1, no multipliers): selection, seed 0
#       otherwise                                              -> stop and ask the user (exit 20)
#   4 summary of every cell (nmse, stopped_at, credit cosine, peak gain) to <jobdir>/rho_ablation_summary.csv
# Resumable: finished, stopped and diverged runs are skipped; the decision is recomputed from the same files.
# Exit 0 = branch finished, 20 = decision needs the user, other = failure (see sequence.txt).
set +e; set -u
P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); mkdir -p "$JOBDIR"; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; [ -x "$PY" ] || { echo "PY not found: $PY"; exit 3; }
L="$JOBDIR/sequence.txt"; B=runs_vit/stageA; LOCK=$B/.gpu.lock; D=10; T=20; GI=12; STOP="--stop-cos 0.1 --stop-window 1000"
log() { echo "$(date '+%m-%d %H:%M') [rho] $*" | tee -a "$L" >&2; }   # stderr: helpers return values on stdout
FAILF="$JOBDIR/.fail"; rm -f "$FAILF"
mkdir -p runs_vit/rho; exec 8>runs_vit/rho/.job.lock; flock -n 8 || { log "another rho job is running"; exit 9; }
FREE=$(df -BG --output=avail . | tail -1 | tr -dc 0-9); [ "$FREE" -ge 20 ] || { log "only ${FREE} GB free"; exit 10; }
gpu() { flock "$LOCK" "$@"; }                  # waits for the GPU lock (run after tier 1 in the same tmux window)
log "start at $(git rev-parse --short HEAD) on $(hostname)"
read T0 GI0 < <($PY -c "import json; d=json.load(open('$B/a0/a0_choice.json')); print(d['T'], d['gn_iters'])") || exit 7
[ "$T0 $GI0" = "$T $GI" ] || { log "a0_choice is T=$T0 gn=$GI0, expected $T $GI"; exit 7; }
for s in 0 1 2; do [ -f $B/epc_alm_blk4_d10_lr3e-3_e25_full_s${s}_T20g12/report.json ] || { log "E7 seed $s report missing (needed for D1)"; exit 7; }; done

dir() { echo "$B/$1_d${D}_lr$2_e$3_$4_s$5_T${T}g${GI}"; }   # arm lr epochs split seed
run() {  # arm lr epochs split seed -> 0 done (incl. stopped) | 3 diverged | other failure
  local d; d=$(dir "$@")
  [ -f "$d/report.json" ] && return 0
  [ -f "$d/diverged.json" ] && { log "skip $(basename $d): diverged earlier"; return 3; }
  gpu $PY -W ignore train_pred_vit.py --arm $1 --depth $D --lr $2 --epochs $3 --split $4 --seed $5 --T $T --gn-iters $GI $STOP --out "$d" >> "$d.log" 2>&1
  local rc=$?; log "train $(basename $d) rc=$rc"
  case $rc in 0) grep -q "STOP RULE" "$d.log" && log "  $(basename $d) STOPPED by the pre-registered rule";; 3) log "  DIVERGED (recorded)";; *) touch "$FAILF";; esac
  return $rc
}
best() {  # arm lrs... -> selected lr on stdout (or "none"); the table goes to the log
  $PY - "$B" "$D" "$T" "$GI" "$@" <<'PYX' | tee -a "$L" | tail -1
import json, math, os, sys
B, d, T, GI, arm, *lrs = sys.argv[1:]; tab = {}
for lr in lrs:
    t = f"{B}/{arm}_d{d}_lr{lr}_e5_val_s0_T{T}g{GI}"
    if os.path.exists(t + "/report.json"):
        r = json.load(open(t + "/report.json")); v = r["eval"]["clean"]["nmse"]
        tab[lr] = v if math.isfinite(v) and not r.get("stopped_at") else math.inf
    else:
        tab[lr] = math.inf                       # diverged or failed
print(f"   lr table {arm}: " + ", ".join(f"{k}: {v:.4f}" for k, v in tab.items()))
print("none" if all(math.isinf(v) for v in tab.values()) else min(tab, key=tab.get))
PYX
}
select_lr() {  # arm lrs... -> runs the 5-epoch selection (adds 3e-4 if the lowest grid lr wins), echoes the lr
  local arm=$1; shift; local lrs="$*" lr
  for l in $lrs; do run $arm $l 5 val 0; done
  lr=$(best $arm $lrs)
  if [ "$lr" = "1e-3" ]; then run $arm 3e-4 5 val 0; lr=$(best $arm 3e-4 $lrs); fi
  log "$arm selected lr: $lr"; echo "$lr"
}

# 0. GPU gate and smoke (fatal): 3 steps of each new arm at depth 10; rho as intended, finite
ARCH=vit bash job_stageA.sh "$P" "$JOBDIR" gpugate $D; rc=$?; log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4
SM=runs_vit/rho/smoke; rm -rf $SM; mkdir -p $SM
for arm in epc_alm_r1 epc_r1 epc_alm_r1e3 spc_alm_blk4; do
  gpu $PY -W ignore train_pred_vit.py --arm $arm --depth $D --lr 3e-3 --split val --seed 0 --T $T --gn-iters $GI --max-steps 3 $STOP --out $SM/$arm > $SM/$arm.log 2>&1 || { log "smoke $arm failed"; exit 5; }
done
$PY - $SM >> "$L" 2>&1 <<'PYX'
import json, math, sys
SM = sys.argv[1]; bad = []; want = {"epc_alm_r1": 1.0, "epc_r1": 1.0, "epc_alm_r1e3": 1000.0}
for arm in ("epc_alm_r1", "epc_r1", "epc_alm_r1e3", "spc_alm_blk4"):
    r = json.load(open(f"{SM}/{arm}/report.json")); l = r["log"]
    if not all(math.isfinite(x["loss"]) and "leaf_cos" in x for x in l): bad.append((arm, "loss/credit"))
    if arm in want and not all(x["rho"] == want[arm] for x in l): bad.append((arm, "rho", [x["rho"] for x in l]))
    if arm == "spc_alm_blk4" and not all(x.get("rho_mode") == "per-block" and x["rho_used_min"] >= 1.0 for x in l): bad.append((arm, "per-block rho"))
    print(f"SMOKE {arm}: rho {[x['rho'] for x in l]} cos_bp {[round(x['cos_bp'], 3) for x in l]} sec {l[-1]['sec']}")
print("SMOKE", "PASS" if not bad else f"FAIL {bad}"); sys.exit(1 if bad else 0)
PYX
rc=$?; log "smoke checks rc=$rc"; [ $rc -eq 0 ] || exit 5

# 1-2. E1 selection, E7 fairness control at 1e-2, E1 seed 0
LR1=$(select_lr epc_alm_r1 1e-3 3e-3 1e-2)
run epc_alm_blk4 1e-2 5 val 0
best epc_alm_blk4 3e-4 1e-3 3e-3 1e-2 > /dev/null    # table only: E7's selection with 1e-2 added (not acted on; flagged in the summary)
[ "$LR1" = none ] && { log "E1: no lr trained (all diverged/stopped/failed) -> counted as FAIL"; }
[ "$LR1" = none ] || run epc_alm_r1 $LR1 25 full 0

# 3. decision D1 (pre-registered)
DEC=$($PY - "$B" "$(dir epc_alm_r1 ${LR1} 25 full 0)" "$LR1" "$JOBDIR" <<'PYX' | tee -a "$L" | tail -1
import json, math, os, statistics as S, sys
B, d, lr, J = sys.argv[1:]
e7 = [json.load(open(f"{B}/epc_alm_blk4_d10_lr3e-3_e25_full_s{s}_T20g12/report.json"))["eval"]["clean"]["nmse"] for s in (0, 1, 2)]
m, s = S.mean(e7), S.stdev(e7); out = {"E7": e7, "E7_mean": m, "E7_sd": s, "same_max": m + s, "fail_min": 0.30, "E1_lr": lr}
if lr == "none" or os.path.exists(d + "/diverged.json"):
    out.update(E1=None, why="no lr trained" if lr == "none" else "diverged", decision="FAIL")
elif not os.path.exists(d + "/report.json"):
    out.update(E1=None, decision="INCOMPLETE")
else:
    r = json.load(open(d + "/report.json")); v = r["eval"]["clean"]["nmse"]; st = r.get("stopped_at", 0)
    out.update(E1=v, stopped_at=st)
    out["decision"] = "FAIL" if (st or not math.isfinite(v) or v >= 0.30) else "SAME" if v <= m + s else "ASK"
json.dump(out, open(os.path.join(J, "decision_D1.json"), "w"), indent=1)
print(f"   D1: E1 = {out['E1']} vs E7 {m:.4f} +- {s:.4f} (same <= {m + s:.4f}, fail >= 0.30) -> {out['decision']}"); print(out["decision"])
PYX
)
log "D1 decision: $DEC"
case "$DEC" in
  SAME)
    for s in 1 2; do run epc_alm_r1 $LR1 25 full $s; done
    LR2=$(select_lr epc_r1 1e-3 3e-3 1e-2); [ "$LR2" = none ] || run epc_r1 $LR2 25 full 0 ;;
  FAIL)
    LR3=$(select_lr epc_alm_r1e3 1e-3 3e-3 1e-2); [ "$LR3" = none ] || for s in 0 1; do run epc_alm_r1e3 $LR3 25 full $s; done
    for l in 1e-3 3e-3; do run spc_alm_blk4 $l 5 val 0; done
    LRS=$(best spc_alm_blk4 1e-3 3e-3); log "spc_alm_blk4 selected lr: $LRS"; [ "$LRS" = none ] || run spc_alm_blk4 $LRS 25 full 0 ;;
  ASK) log "E1 is between 'same as E7' and 'fails': stopping for the user's decision (pre-registered)" ;;
  *) log "D1 could not be made ($DEC)"; touch "$FAILF" ;;
esac

# 4. summary of every cell trained here (and the reference cells), from the reports and 200-step logs
$PY - "$B" "$JOBDIR/rho_ablation_summary.csv" <<'PYX' >> "$L" 2>&1
import csv, glob, json, math, os, statistics as S, sys
B, out = sys.argv[1:]; rows = []
cell = {"epc_alm_r1": "E1", "epc_r1": "E2", "epc_alm_r1e3": "E3", "spc_alm_blk4": "S2", "epc_alm_blk4": "E7", "epc_alm_k4": "E4",
        "epc_k4": "E5", "epc_k16": "E6", "spc_u1": "S1", "bp": "BP"}
for d in sorted(glob.glob(f"{B}/*_d10_lr*_e*_s*")):
    if not os.path.isdir(d): continue
    n = os.path.basename(d); arm = n.split("_d10_")[0]
    if arm not in cell: continue
    f = d + "/report.json"; dv = os.path.exists(d + "/diverged.json")
    if not os.path.exists(f) and not dv: continue
    r = json.load(open(f)) if os.path.exists(f) else json.load(open(d + "/train_log.json"))
    lg = r.get("log", []); lc = [S.median(x["leaf_cos"]) for x in lg if "leaf_cos" in x]
    rows.append({"cell": cell[arm], "run": n, "nmse": r["eval"]["clean"]["nmse"] if "eval" in r else "", "diverged": int(dv),
                 "stopped_at": r.get("stopped_at", 0), "median_leafcos_med": round(S.median(lc), 4) if lc else "",
                 "median_leafcos_min": round(min(lc), 4) if lc else "", "peak_gain_med": max((x.get("gain_med", 0) for x in lg), default=""),
                 "commit": r.get("commit", "")})
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"summary: {len(rows)} runs -> {out}")
PYX
[ -e "$FAILF" ] && { log "finished with failures"; exit 1; }
[ "$DEC" = ASK ] && { log "done up to D1; waiting for the user"; exit 20; }
log "done ($DEC branch)"
