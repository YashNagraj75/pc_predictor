#!/usr/bin/env bash
# ResNet at T = 10, g = 4, seeds 0-2 (cheap_prereg.md, amendment 2).   bash job_cheap_rn.sh <root> <jobdir> <sequence.txt of job_cheap>
#   Gate and smoke run at once, beside job_cheap's last training run; training waits for "CHEAP DONE".  Resumable.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); PREV="$3"; cd "$P/Q1-PhaseA" || exit 2
export ARCH=resnet JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$JOBDIR/sequence.txt"; B=runs_vit/cheap_rn; mkdir -p $B runs_vit/stageA_rn; fail=0
log() { echo "$(date '+%m-%d %H:%M') [cheap_rn] $*" | tee -a "$L" >&2; }
trap 'tail -1 "$L" 2>/dev/null | grep -q "CHEAP_RN DONE" || log "CHEAP_RN DONE fail=1 (ended early)"' EXIT
exec 8>$B/.job.lock; flock -n 8 || { log "another cheap_rn job is running"; exit 9; }
log "start at $(git rev-parse --short HEAD) on $(hostname); md5 $(cat cheap_prereg.md cheap_summary.py job_cheap_rn.sh | md5sum | cut -c1-8)"
if [ ! -f $B/gate.ok ]; then
  bash job_stageA.sh "$P" "$JOBDIR" gpugate 20; rc=$?; log "gpu gate rc=$rc ($(grep -o '"ckpt": "[^"]*"' "$JOBDIR/gpu_gate_gpugate20.log" | head -1))"; [ $rc -eq 0 ] || exit 4; touch $B/gate.ok
fi
ARM="--arch resnet --arm epc_alm_blk4 --depth 20 --lr 3e-3 --T 10 --gn-iters 4"
rm -rf $JOBDIR/smoke; $PY -W ignore train_pred_vit.py $ARM --seed 0 --split val --max-steps 3 --out $JOBDIR/smoke > "$JOBDIR/smoke.log" 2>&1
$PY -c "
import json, math; r = json.load(open('$JOBDIR/smoke/report.json')); l = r['log']; c = r['cfg']
assert l and all(math.isfinite(x['loss']) and x['rho_mode'] == 'per-block' for x in l) and (c['arch'], c['T'], c['gn_iters'], c['depth']) == ('resnet', 10, 4, 20), (l, c)
print('SMOKE ok, cos', [round(x['cos_bp'], 4) for x in l], 'sec', l[-1]['sec'])" >> "$L" 2>&1 || { log "smoke FAILED"; exit 5; }
log "waiting for the transformer runs"; until grep -q "CHEAP DONE" "$PREV"; do sleep 20; done; log "$(grep 'CHEAP DONE' "$PREV" | tail -1)"
z=$B/epc_alm_blk4_d20_lr3e-3_e25_full_s0_T10g4
for s in 0 1 2; do
  d=$B/epc_alm_blk4_d20_lr3e-3_e25_full_s${s}_T10g4
  if [ $s -gt 0 ] && { [ -f $z/diverged.json ] || $PY -c "import json,math,sys; v=json.load(open('$z/report.json'))['eval']['clean']['nmse']; sys.exit(0 if not math.isfinite(v) or v>=0.40 else 1)" 2>/dev/null; }; then log "seed 0 failed: seed $s not started (user decides)"; continue; fi
  for try in 1 2 3; do
    { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } && break
    log "s$s try $try"; $PY -W ignore train_pred_vit.py $ARM --epochs 25 --split full --seed $s --out $d >> $d.log 2>&1; rc=$?; log "s$s rc=$rc"
    [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
  done
  if [ -f $d/report.json ]; then log "  clean nmse $($PY -c "import json; print(round(json.load(open('$d/report.json'))['eval']['clean']['nmse'], 4))")"
  elif [ -f $d/diverged.json ]; then log "  DIVERGED"; else log "  did not finish"; fail=1; fi
  $PY cheap_summary.py $B "$JOBDIR/cheap_summary.json" >> "$L" 2>&1 || fail=1; cp "$JOBDIR/cheap_summary.json" $B/
done
log "CHEAP_RN DONE fail=$fail"; exit $fail
