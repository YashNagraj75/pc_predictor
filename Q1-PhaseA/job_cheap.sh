#!/usr/bin/env bash
# Cheaper inference in training (user OK 2026-12-22; readings: cheap_prereg.md).   bash job_cheap.sh <root> <jobdir>
#   0 GPU-vs-CPU gradient gate and a 3-step smoke of both settings (fatal); then T10g4 s0, T5g4 s0, T10g4 s1 s2, T5g4 s1 s2.
#   A setting whose seed 0 failed (diverged or nmse >= 0.25) is not continued.  Resumable: finished/diverged runs are skipped.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$JOBDIR/sequence.txt"; B=runs_vit/cheap; mkdir -p $B runs_vit/stageA; fail=0
log() { echo "$(date '+%m-%d %H:%M') [cheap] $*" | tee -a "$L" >&2; }
trap 'tail -1 "$L" 2>/dev/null | grep -q "CHEAP DONE" || log "CHEAP DONE fail=1 (ended early)"' EXIT
exec 8>$B/.job.lock; flock -n 8 || { log "another cheap job is running"; exit 9; }
log "start at $(git rev-parse --short HEAD) on $(hostname); $(nvidia-smi --query-gpu=name --format=csv,noheader); md5 $(cat cheap_prereg.md cheap_summary.py job_cheap.sh | md5sum | cut -c1-8)"
if [ ! -f $B/gate.ok ]; then
  ARCH=vit bash job_stageA.sh "$P" "$JOBDIR" gpugate 10; rc=$?; log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4; touch $B/gate.ok
fi
arm() { echo "--arm epc_alm_blk4 --depth 10 --lr 3e-3 --T $1 --gn-iters 4"; }
for T in 10 5; do
  rm -rf $JOBDIR/smoke$T; $PY -W ignore train_pred_vit.py $(arm $T) --seed 0 --split val --max-steps 3 --out $JOBDIR/smoke$T > "$JOBDIR/smoke$T.log" 2>&1
  $PY -c "
import json, math; r = json.load(open('$JOBDIR/smoke$T/report.json')); l = r['log']
assert l and all(math.isfinite(x['loss']) and x['rho_mode'] == 'per-block' for x in l) and (r['cfg']['T'], r['cfg']['gn_iters']) == ($T, 4), l
print('SMOKE T$T ok, cos', [round(x['cos_bp'], 4) for x in l], 'sec', l[-1]['sec'])" >> "$L" 2>&1 || { log "smoke T$T FAILED"; exit 5; }
done
seed0_failed() { [ -f $1/diverged.json ] || $PY -c "import json,math,sys; v=json.load(open('$1/report.json'))['eval']['clean']['nmse']; sys.exit(0 if not math.isfinite(v) or v>=0.25 else 1)" 2>/dev/null; }
run() {  # T seed
  local n=epc_alm_blk4_d10_lr3e-3_e25_full_s$2_T$1g4 z=$B/epc_alm_blk4_d10_lr3e-3_e25_full_s0_T$1g4; local d=$B/$n
  if [ $2 -gt 0 ] && seed0_failed $z; then log "T$1 seed 0 failed: seed $2 not started (user decides)"; return; fi
  for try in 1 2 3; do
    [ -f $d/report.json ] || [ -f $d/diverged.json ] && break
    log "T$1 s$2 try $try"; $PY -W ignore train_pred_vit.py $(arm $1) --epochs 25 --split full --seed $2 --out $d >> $d.log 2>&1; rc=$?; log "T$1 s$2 rc=$rc"
    [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
  done
  if [ -f $d/report.json ]; then log "  clean nmse $($PY -c "import json; print(round(json.load(open('$d/report.json'))['eval']['clean']['nmse'], 4))")"
  elif [ -f $d/diverged.json ]; then log "  DIVERGED"; else log "  did not finish"; fail=1; fi
  $PY cheap_summary.py $B "$JOBDIR/cheap_summary.json" >> "$L" 2>&1 || fail=1; cp "$JOBDIR/cheap_summary.json" $B/
}
run 10 0; run 5 0
if [ "${ALL_SEEDS:-0}" = 1 ]; then run 10 1; run 10 2; run 5 1; run 5 2; fi     # off by default: user 2026-12-22, seed 0 first
log "CHEAP DONE fail=$fail"; exit $fail
