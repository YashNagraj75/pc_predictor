#!/usr/bin/env bash
# Standard PC baseline: lr 1e-2 screen, seeds 1 and 2, one full run at 1e-2 where it wins (spc_seeds_prereg.md).
#   bash job_spc_seeds.sh <root> <jobdir> [<pattern of a job to wait for>]     Resumable: finished/diverged runs are skipped.
set -u; P=$(readlink -f "$1"); mkdir -p "$2"; J=$(readlink -f "$2"); W="${3:-}"; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L=$J/sequence.txt; O=runs_vit/spc_seeds; mkdir -p $O; log() { echo "$(date '+%m-%d %H:%M') [spc] $*" | tee -a "$L" >&2; }
exec 8>$O/.job.lock; flock -n 8 || { log "already running"; exit 9; }
log "start at $(git rev-parse --short HEAD); waiting"; if [ -n "$W" ]; then while pgrep -f "$W" > /dev/null; do sleep 30; done; fi
exec 9>>runs_vit/stageA/.gpu.lock; flock 9; log "GPU lock taken"
net() { [ $1 = vit ] && echo "--arch vit --depth 10" || echo "--arch resnet --depth 20"; }
old() { [ $1 = vit ] && echo "runs_vit/stageA/spc_u1_d10" || echo "runs_vit/stageA_rn/spc_u1_d20"; }
err() { $PY -c "import json; print(round(json.load(open('$1/report.json'))['eval']['clean']['nmse'], 4))"; }
for a in vit resnet; do
  [ -f $O/check_$a.ok ] && continue
  rm -rf $J/check_$a; $PY -W ignore train_pred_vit.py --arm spc_u1 $(net $a) --lr 3e-3 --epochs 25 --split full --seed 0 --max-steps 3 --out $J/check_$a > $J/check_$a.log 2>&1
  $PY -c "
import json; x = [json.load(open(p + '/report.json'))['log'][0] for p in ('$J/check_$a', '$(old $a)_lr3e-3_e25_full_s0_T20g12')]
d = abs(x[0]['loss'] / x[1]['loss'] - 1); print('CHECK $a', x[0]['step'], x[1]['step'], x[0]['loss'], x[1]['loss'], d); c = abs(x[0]['cos_bp'] - x[1]['cos_bp']); print('  cosine to BP', x[0]['cos_bp'], x[1]['cos_bp']); assert x[0]['step'] == x[1]['step'] and d <= 1e-3 and c <= 1e-2" >> $L 2>&1 || { log "check $a FAILED"; exit 5; }
  touch $O/check_$a.ok
done
run() {  # net lr epochs split seed
  local d=$O/$1_lr$2_e$3_$4_s$5
  for try in 1 2 3; do
    { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } && break
    log "$(basename $d) try $try"; $PY -W ignore train_pred_vit.py --arm spc_u1 $(net $1) --lr $2 --epochs $3 --split $4 --seed $5 --out $d >> $d.log 2>&1; rc=$?; log "$(basename $d) rc=$rc"; [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
  done
  if [ -f $d/report.json ]; then log "  clean nmse $(err $d)"; elif [ -f $d/diverged.json ]; then log "  DIVERGED"; else log "  did not finish"; fi
}
for a in vit resnet; do run $a 1e-2 5 val 0; done
for s in 1 2; do for a in vit resnet; do run $a 3e-3 25 full $s; done; done
for a in vit resnet; do
  n=$O/${a}_lr1e-2_e5_val_s0; [ -f $n/report.json ] || { log "$a: no screen result at 1e-2, no full run"; continue; }
  if $PY -c "import sys; sys.exit(0 if $(err $n) < $(err $(old $a)_lr3e-3_e5_val_s0_T20g12) else 1)"; then log "$a: 1e-2 wins on validation"; run $a 1e-2 25 full 0; else log "$a: 3e-3 stays the best rate"; fi
done
log "SPC SEEDS DONE"
