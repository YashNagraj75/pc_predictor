#!/usr/bin/env bash
# (1) Gain-matched PC at T 20 in the early-training study; (2) Tiny ImageNet, T 20, seed 2.   failure_prereg.md amendment 3, tiny_prereg.md amendment 2
#   bash job_final20.sh <main root> <tiny root> <jobdir> [<pattern of a job to wait for>]     Resumable.
set -u; M=$(readlink -f "$1"); P=$(readlink -f "$2"); mkdir -p "$3"; J=$(readlink -f "$3"); W="${4:-}"; L=$J/sequence.txt
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
log() { echo "$(date '+%m-%d %H:%M') [final20] $*" | tee -a "$L" >&2; }
exec 8>$J/.job.lock; flock -n 8 || { log "already running"; exit 9; }
log "start; main $(git -C $M rev-parse --short HEAD), tiny $(git -C $P rev-parse --short HEAD); waiting"; if [ -n "$W" ]; then while pgrep -f "$W" > /dev/null; do sleep 30; done; fi
exec 9>>$M/Q1-PhaseA/runs_vit/stageA/.gpu.lock; flock 9; log "GPU lock taken"
cd $M/Q1-PhaseA || exit 2
early() { for try in 1 2; do ../.venv/bin/python -W ignore failure_study.py run runs_vit/failure "$@" --arms ours20 >> $J/early.log 2>&1; rc=$?; log "early $* try $try rc=$rc"; [ $rc -eq 0 ] && break; sleep 60; done; }
early --seed 0; early --seed 1; early --seed 0 --arch resnet; log "EARLY DONE"
cd $P/Q1-PhaseA || exit 2; PY=$P/.venv/bin/python; R=runs_vit/tiny; d=$R/pc_T20_s2
for try in 1 2 3; do
  { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } && break
  $PY -W ignore train_pred_vit.py --v0-dir $R/v0_e150 --depth 10 --arm epc_alm_blk4 --lr 3e-3 --split full --seed 2 --sched-steps 4875 --T 20 --gn-iters 12 \
    --stop-cos 0.1 --stop-window 1000 --watch-from 10 --watch-every 10 --out $d >> $d.log 2>&1; rc=$?; log "tiny s2 try $try rc=$rc"
  [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
done
$PY tiny_summary.py $R T20 "$J/tiny20_summary.json" >> "$L" 2>&1
bad=$($PY -c "
import json; x = json.load(open('$J/tiny20_summary.json'))['pc'].get('2'); print(1 if x is None or x['failed'] or x['collapse_logs'] else 0)")
if [ "$bad" = 0 ]; then rm -rf "$d/watch"; log "no collapse, snapshots deleted"; else log "COLLAPSE or failure, snapshots kept"; fi
log "FINAL20 DONE"
