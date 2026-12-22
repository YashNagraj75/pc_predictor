#!/usr/bin/env bash
# Tiny ImageNet: encoder, then BP and gain-matched PC predictors (user OK 2026-12-22).  Readings: tiny_prereg.md.
#   bash job_tiny.sh <root> <jobdir> [<main root, for the GPU gate and the shared GPU lock>]      env: PC_T (default 20)
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); M=$(readlink -f "${3:-$1}"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; [ -x "$PY" ] || { echo "PY not found: $PY"; exit 3; }
L="$JOBDIR/sequence.txt"; LOCK=$M/Q1-PhaseA/runs_vit/stageA/.gpu.lock; R=runs_vit/tiny; T=${PC_T:-20}
log() { echo "$(date '+%m-%d %H:%M') [tiny] $*" | tee -a "$L" >&2; }
mkdir -p $R; exec 8>$R/.job.lock; flock -n 8 || { log "another tiny job is running"; exit 9; }
FREE=$(df -BG --output=avail . | tail -1 | tr -dc 0-9); [ "$FREE" -ge 30 ] || { log "only ${FREE} GB free"; exit 10; }
[ -f ../data/tiny-imagenet/tiny64.npz ] || { log "tiny64.npz missing"; exit 7; }
gpu() { flock "$LOCK" "$@"; }
log "start at $(git rev-parse --short HEAD) on $(hostname); PC T=$T; dirty: $(git status --porcelain -uno | wc -l)"
until (cd "$M/Q1-PhaseA" && ARCH=vit bash job_stageA.sh "$M" "$JOBDIR" gpugate 10); rc=$?; [ $rc -ne 9 ]; do log "gate: GPU lock busy, waiting"; sleep 300; done
log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4

# 1. encoder (resumable); second and last attempt at 300 epochs if the gate fails
enc=""
for a in "150 8" "300 15"; do
  set -- $a; d=$R/v0_e$1
  if [ ! -f $d/v0_report.json ]; then
    for try in 1 2 3; do gpu $PY -W ignore vit_ijepa.py --dataset tiny --epochs $1 --warmup $2 --out $d >> "$JOBDIR/v0_e$1.log" 2>&1; rc=$?; log "encoder $1 epochs try $try rc=$rc"; [ -f $d/v0_report.json ] && break; [ $rc -eq 3 ] && break; sleep 60; done
  fi
  [ -f $d/v0_report.json ] || { log "encoder $1 epochs: no report (aborted: collapsed or crashed)"; continue; }
  $PY - $d/v0_report.json >> "$L" <<'PYX' && { enc=$d; break; }
import json, sys
g = json.load(open(sys.argv[1]))["gate"]; f = lambda n: {k: round(g[n][k], 4) for k in ("knn_centred", "linear", "eff_rank") if k in g[n]}
print("   ENCODER GATE", "PASS" if g["pass"] else "FAIL", f("trained"), "bars", round(g["bar_knn_centred"], 4), round(g["bar_linear"], 4), "raw", f("raw_pixels"), "init", f("random_init_0")); sys.exit(0 if g["pass"] else 1)
PYX
done
[ -n "$enc" ] || { log "encoder gate failed twice: stopping, no PC run (the user decides)"; exit 6; }
log "encoder: $enc"; V0="--v0-dir $enc"

run() {  # name args... -> 0 done | 3 diverged | 1 failed twice
  local d=$R/$1; shift
  for try in 1 2; do
    [ -f $d/report.json ] && return 0; [ -f $d/diverged.json ] && { log "$(basename $d): diverged"; return 3; }
    gpu $PY -W ignore train_pred_vit.py $V0 --depth 10 "$@" --out $d >> $d.log 2>&1; local rc=$?; log "$(basename $d) try $try rc=$rc"
    grep -q "STOP RULE" $d.log && log "  STOPPED by the pre-registered rule"; [ $rc -eq 0 ] && return 0; [ $rc -eq 3 ] && return 3; sleep 120
  done; return 1
}
# 2. BP learning rate on held-out training images
for lr in 1e-3 3e-3 1e-2; do run bp_lr${lr}_val --arm bp --lr $lr --split val --seed 0 --sched-steps 975 || { [ $? -eq 3 ] || { log "lr selection incomplete"; exit 1; }; }; done
LR=$($PY -c "
import json, os
r = {l: json.load(open(f'$R/bp_lr{l}_val/report.json'))['eval']['clean']['nmse'] for l in ('1e-3', '3e-3', '1e-2') if os.path.exists(f'$R/bp_lr{l}_val/report.json')}
print(min(r, key=r.get)); json.dump(r, open('$R/bp_lr_selection.json', 'w'))"); log "BP lr $LR from $(cat $R/bp_lr_selection.json)"
[ -n "$LR" ] || exit 1
# 3. smoke of PC (fatal), then the runs
rm -rf $R/smoke; gpu $PY -W ignore train_pred_vit.py $V0 --depth 10 --arm epc_alm_blk4 --lr 3e-3 --split val --seed 0 --T $T --gn-iters 12 --max-steps 3 --out $R/smoke > "$JOBDIR/smoke.log" 2>&1
$PY -c "
import json, math; l = json.load(open('$R/smoke/report.json'))['log']; assert l and all(math.isfinite(x['loss']) and x.get('rho_mode') == 'per-block' for x in l); print('   SMOKE ok cos', [round(x['cos_bp'], 3) for x in l], 'sec', l[-1]['sec'])" >> "$L" 2>&1 || { log "smoke FAILED"; exit 5; }
fail=0
summary() { $PY - $R $T "$JOBDIR/tiny_summary.json" >> "$L" 2>&1 <<'PYX'
import glob, json, math, os, statistics as S, sys
R, T, out = sys.argv[1:]; rep = lambda d: json.load(open(d + "/report.json")) if os.path.exists(d + "/report.json") else None
bp = [rep(d) for d in sorted(glob.glob(f"{R}/bp_s?"))]; bp = [r["eval"]["clean"]["nmse"] for r in bp if r]; m = S.mean(bp) if bp else math.nan
o = {"bp": bp, "bp_mean": m, "bp_sd": S.stdev(bp) if len(bp) > 1 else None, "pc": {}}
for s in (0, 1, 2):
    d = f"{R}/pc_T{T}_s{s}"; r = rep(d); dv = os.path.exists(d + "/diverged.json")
    if not r and not dv: continue
    g = [x for x in (r or json.load(open(d + "/train_log.json")))["log"] if x["step"] % 200 == 0 and "gain_med" in x]
    v = r["eval"]["clean"]["nmse"] if r else math.inf; low = [x["gain_med"] < 1 and x["step"] > 400 for x in g]
    o["pc"][s] = {"nmse": v, "gap": v / m - 1, "failed": bool(dv or (r and r.get("stopped_at", 0)) or not v / m - 1 < 1), "collapses": sum(a and not b for a, b in zip(low, [False] + low[:-1])),
                  "peak_gain": max((x["gain_med"] for x in g), default=None), "median_cos_bp": S.median(x["cos_bp"] for x in g) if g else None}
if len(o["pc"]) == 3 and len(bp) == 3:
    n = sum(x["failed"] for x in o["pc"].values()); gm = S.mean(x["gap"] for x in o["pc"].values()); o["mean_gap"] = gm
    o["reading"] = "feasibility does not carry over to the second dataset" if n >= 2 else "trains on two of three seeds; unreliable on the second dataset" if n == 1 else \
        "feasibility carries over, with a gap similar to CIFAR-10's (+11.9%)" if gm <= 0.20 else "PC trains on the second dataset, with a larger gap"
json.dump(o, open(out, "w"), indent=1); print("   SUMMARY", json.dumps(o))
PYX
}
for s in 0 1 2; do run bp_s$s --arm bp --lr $LR --split full --seed $s --sched-steps 4875 || fail=1; done; summary
for s in 0 1 2; do
  run pc_T${T}_s$s --arm epc_alm_blk4 --lr 3e-3 --split full --seed $s --sched-steps 4875 --T $T --gn-iters 12 --stop-cos 0.1 --stop-window 1000; [ $? -eq 1 ] && fail=1; summary
done
log "done fail=$fail"; exit $fail
