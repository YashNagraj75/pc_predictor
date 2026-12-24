#!/usr/bin/env bash
# Tiny ImageNet at T = 10, g = 4 (tiny_prereg.md, amendment 1), then the CIFAR-10 replay or nothing, then the paused T = 20 seed 0.
#   bash job_tiny10.sh <tiny root> <jobdir> <main root> <pid of job_tiny.sh> <jobdir of job_collapse>
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); M=$(readlink -f "$3"); OLD=$4; CJ=$5; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$JOBDIR/sequence.txt"; LOCK=$M/Q1-PhaseA/runs_vit/stageA/.gpu.lock; R=runs_vit/tiny; V0="--v0-dir $R/v0_e150"; S0=$R/pc_T20_s0
log() { echo "$(date '+%m-%d %H:%M') [tiny10] $*" | tee -a "$L" >&2; }
trap 'tail -1 "$L" 2>/dev/null | grep -q "TINY10 DONE" || log "TINY10 DONE fail=1 (ended early)"' EXIT
log "start at $(git rev-parse --short HEAD); waiting for the next checkpoint of the T20 seed 0 run"
touch "$JOBDIR/.marker"
until [ -f $S0/report.json ] || [ $S0/ckpt.eqx -nt "$JOBDIR/.marker" ]; do sleep 10; done
if [ ! -f $S0/report.json ]; then
  sleep 15; ps -p $OLD -o args= | grep -q job_tiny.sh && kill $OLD; sleep 1; pkill -f "train_pred_vit.py --v0-dir $R/v0_e150 .*--out $S0"; sleep 5
  log "T20 seed 0 paused; its last lines: $(grep '"step"' $S0.log | tail -1 | cut -c1-60), checkpoint $(date -r $S0/ckpt.eqx '+%H:%M')"
else ps -p $OLD -o args= | grep -q job_tiny.sh && kill $OLD; pkill -f "gpu.lock .*pc_T20_s1"; log "T20 seed 0 had finished"; fi
pgrep -f "train_pred_vit.py .*$R/pc_T20" > /dev/null && { log "a T20 run is still alive: stopping here"; exit 8; }
gpu() { flock "$LOCK" "$@"; }
A="$V0 --depth 10 --arm epc_alm_blk4 --lr 3e-3"
rm -rf $R/smoke10; gpu $PY -W ignore train_pred_vit.py $A --split val --seed 0 --T 10 --gn-iters 4 --max-steps 3 --watch-from 1 --watch-every 1 --out $R/smoke10 > "$JOBDIR/smoke.log" 2>&1
$PY -c "
import json, math, os; r = json.load(open('$R/smoke10/report.json')); l = r['log']; assert l and all(math.isfinite(x['loss']) and x.get('rho_mode') == 'per-block' for x in l) and (r['cfg']['T'], r['cfg']['gn_iters']) == (10, 4) and len(os.listdir('$R/smoke10/watch')) == 3
print('   SMOKE ok cos', [round(x['cos_bp'], 3) for x in l], 'sec', l[-1]['sec'])" >> "$L" 2>&1 || { log "smoke FAILED"; exit 5; }
rm -rf $R/smoke10; fail=0; col=0
for s in 0 1 2; do
  d=$R/pc_T10g4_s$s
  for try in 1 2 3; do
    { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } && break
    gpu $PY -W ignore train_pred_vit.py $A --split full --seed $s --sched-steps 4875 --T 10 --gn-iters 4 --stop-cos 0.1 --stop-window 1000 --watch-from 10 --watch-every 10 --out $d >> $d.log 2>&1; rc=$?; log "$(basename $d) try $try rc=$rc"
    [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
  done
  { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } || fail=1
  $PY tiny_summary.py $R T10g4 "$JOBDIR/tiny10_summary.json" >> "$L" 2>&1
  bad=$($PY -c "
import json; x = json.load(open('$JOBDIR/tiny10_summary.json'))['pc'].get('$s'); print(1 if x is None or x['failed'] or x['collapse_logs'] else 0)")
  if [ "$bad" = 0 ]; then rm -rf "$d/watch"; log "$(basename $d): no collapse, snapshots deleted"; else col=1; log "$(basename $d): COLLAPSE or failure, snapshots kept ($(du -sh $d/watch 2>/dev/null | cut -f1))"; fi
done
if [ $col = 0 ] && [ $fail = 0 ]; then log "no T10 collapse: CIFAR-10 seed 1 replay"; bash $M/Q1-PhaseA/job_collapse.sh "$M" "$CJ"; else log "replay not started: a T10 seed collapsed, failed or did not finish (user decides)"; fi
[ -f $S0/report.json ] || { gpu $PY -W ignore train_pred_vit.py $A --split full --seed 0 --sched-steps 4875 --T 20 --gn-iters 12 --stop-cos 0.1 --stop-window 1000 --out $S0 >> $S0.log 2>&1; log "T20 seed 0 resumed and finished rc=$?"; }
$PY tiny_summary.py $R T20 "$JOBDIR/tiny20_summary.json" >> "$L" 2>&1
log "TINY10 DONE fail=$fail collapse=$col"; exit $fail
