#!/usr/bin/env bash
# Tiny ImageNet, T = 20, g = 12, seed 1, with full-state snapshots every 10 steps (collapse_prereg.md, amendment 1).
#   bash job_tiny20s1.sh <tiny root> <jobdir> <main root>        Resumable.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); J=$(readlink -f "$2"); M=$(readlink -f "$3"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$J/sequence.txt"; LOCK=$M/Q1-PhaseA/runs_vit/stageA/.gpu.lock; R=runs_vit/tiny; d=$R/pc_T20_s1
log() { echo "$(date '+%m-%d %H:%M') [tiny20s1] $*" | tee -a "$L" >&2; }
trap 'tail -1 "$L" 2>/dev/null | grep -q "TINY20S1 DONE" || log "TINY20S1 DONE fail=1 (ended early)"' EXIT
exec 8>$R/.tiny20s1.lock; flock -n 8 || { log "already running"; exit 9; }
log "start at $(git rev-parse --short HEAD), dirty files: $(git status --porcelain -uno | wc -l); $(df -h . | tail -1 | awk '{print $4}') free"
for try in 1 2 3; do
  { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } && break
  flock $LOCK $PY -W ignore train_pred_vit.py --v0-dir $R/v0_e150 --depth 10 --arm epc_alm_blk4 --lr 3e-3 --split full --seed 1 --sched-steps 4875 --T 20 --gn-iters 12 \
    --stop-cos 0.1 --stop-window 1000 --watch-from 10 --watch-every 10 --out $d >> $d.log 2>&1; rc=$?; log "try $try rc=$rc"
  [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
done
$PY tiny_summary.py $R T20 "$J/tiny20_summary.json" >> "$L" 2>&1
bad=$($PY -c "
import json; x = json.load(open('$J/tiny20_summary.json'))['pc'].get('1'); print(1 if x is None or x['failed'] or x['collapse_logs'] else 0)")
if [ "$bad" = 0 ]; then rm -rf "$d/watch"; log "no collapse, snapshots deleted"; else log "COLLAPSE or failure, snapshots kept ($(du -sh $d/watch 2>/dev/null | cut -f1))"; fi
log "TINY20S1 DONE fail=0"
