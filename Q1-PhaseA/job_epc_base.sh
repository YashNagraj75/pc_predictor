#!/usr/bin/env bash
# Original ePC (errors, precision 1, no multipliers), transformer, seeds 0-2 (epc_base_prereg.md).
#   bash job_epc_base.sh <root> <jobdir> [<pattern of a job to wait for>]     Resumable: finished/diverged runs are skipped.
set -u; P=$(readlink -f "$1"); mkdir -p "$2"; J=$(readlink -f "$2"); W="${3:-}"; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L=$J/sequence.txt; O=runs_vit/epc_base; mkdir -p $O; log() { echo "$(date '+%m-%d %H:%M') [epc] $*" | tee -a "$L" >&2; }
exec 8>$O/.job.lock; flock -n 8 || { log "already running"; exit 9; }
log "start at $(git rev-parse --short HEAD); waiting"; if [ -n "$W" ]; then while pgrep -f "$W" > /dev/null; do sleep 30; done; fi
exec 9>>runs_vit/stageA/.gpu.lock; flock 9; log "GPU lock taken"
A="--arch vit --arm epc_r1 --depth 10 --lr 3e-3 --T 20 --gn-iters 12 --epochs 25 --split full"
rm -rf $J/smoke; $PY -W ignore train_pred_vit.py $A --seed 0 --max-steps 3 --out $J/smoke > $J/smoke.log 2>&1
$PY -c "
import json, math; r = json.load(open('$J/smoke/report.json')); l = r['log']; print('SMOKE', r['cfg']['arm'], [(x['step'], x['loss'], x['rho'], x['cos_bp']) for x in l]); assert l and all(math.isfinite(x['loss']) and x['rho'] == 1.0 for x in l)" >> $L 2>&1 || { log "smoke FAILED"; exit 5; }
for s in 0 1 2; do
  d=$O/epc_r1_d10_lr3e-3_e25_full_s${s}_T20g12
  for try in 1 2 3; do
    { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } && break
    log "s$s try $try"; $PY -W ignore train_pred_vit.py $A --seed $s --out $d >> $d.log 2>&1; rc=$?; log "s$s rc=$rc"; [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
  done
  if [ -f $d/report.json ]; then log "  clean nmse $($PY -c "import json; print(round(json.load(open('$d/report.json'))['eval']['clean']['nmse'], 4))")"; elif [ -f $d/diverged.json ]; then log "  DIVERGED"; else log "  did not finish"; fi
done
log "EPC BASE DONE"
