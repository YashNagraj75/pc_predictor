#!/usr/bin/env bash
# EXTRA RUNS (2026-12-20, user choice; pre-registered in extra_runs_prereg.md before any result).   bash job_extra.sh <root> <jobdir>
#   0. ResNet GPU gate first (cheap; a missing prerequisite then fails before any long run).  Marker runs_vit/stageA_rn/gate20.ok.
#   1. Tier-4 repair test, fully-BP arm `bp` (BP predictor rule + BP credit, from the BP stage-A predictor), seeds 0-2,
#      same settings as the repair test (amendment 1), via job_tier4r.sh (its own GPU gates, smoke, damage check).
#      Success = the three bp_s* reports exist and tier4r reached its DONE line (its fail= flag is meaningless for bp only,
#      because its summary needs pcenc/bpfpc runs).
#   2. ResNet predictor (depth 20), BP at lr 1e-2, 25 epochs, full split, seeds 0-2 (the 5-epoch validation screen, tier-1 P5,
#      chose 1e-2 over 3e-3).   Resumable; finished or diverged runs are skipped.   rev 2 after one review (review_t1/extra_review.md)
set +e; set -u
P=$(readlink -f "$1"); J=$(readlink -f "$2"); mkdir -p "$J"; L="$J/sequence.txt"; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; log() { echo "$(date '+%m-%d %H:%M') [extra] $*" | tee -a "$L"; }
trap 'rc=$?; tail -1 "$L" 2>/dev/null | grep -q "EXTRA DONE" || log "EXTRA DONE fail=1 (exit rc=$rc before the end)"' EXIT
log "start at $(git rev-parse --short HEAD) on $(hostname); $(nvidia-smi --query-gpu=name --format=csv,noheader); dirty: $(git status --porcelain -uno | wc -l)"
FAIL=0; RN=runs_vit/stageA_rn
# 0. ResNet gate (bounded wait for the GPU lock)
if [ ! -f $RN/gate20.ok ]; then
  for w in $(seq 1 24); do ARCH=resnet bash job_stageA.sh "$P" "$J" gpugate 20; rc=$?; [ $rc -ne 9 ] && break; log "resnet gate: GPU lock busy"; sleep 300; done
  log "resnet gpu gate rc=$rc ($(grep -o '"ckpt": "[^"]*"' "$J/gpu_gate_gpugate20.log" | head -1))"
  [ $rc -eq 0 ] && touch $RN/gate20.ok
fi
# 1. tier-4 bp arm
SEEDS="0 1 2" ARMS="bp" bash job_tier4r.sh "$P" "$J/tier4r_bp" > "$J/tier4r_bp.console" 2>&1; rc=$?
ok=1; grep -q "TIER4R DONE" "$J/tier4r_bp/sequence.txt" 2>/dev/null || ok=0
for s in 0 1 2; do t=runs_vit/tier4r/bp_s$s; [ -f $t/report.json ] || [ -f $t/diverged.json ] || ok=0; done
log "tier-4 bp arm: rc=$rc (summary rc not meaningful for bp only); complete=$ok; $(grep 'train bp' "$J/tier4r_bp/sequence.txt" | tr '\n' ' ' | cut -c1-900)"
[ $ok -eq 1 ] || FAIL=1
# 2. ResNet BP lr 1e-2
if [ -f $RN/gate20.ok ]; then
  for s in 0 1 2; do
    d=$RN/bp_d20_lr1e-2_e25_full_s$s
    for try in 1 2; do
      [ -f $d/report.json ] && break
      [ -f $d/diverged.json ] && { log "resnet bp lr1e-2 s$s diverged (recorded)"; break; }
      $PY -W ignore train_pred_vit.py --arch resnet --arm bp --depth 20 --lr 1e-2 --epochs 25 --split full --seed $s --out $d >> $d.log 2>&1
      log "resnet bp lr1e-2 s$s try $try rc=$?"
    done
    if [ -f $d/report.json ]; then log "  clean nmse $($PY -c "import json; print(json.load(open('$d/report.json'))['eval']['clean']['nmse'])")"
    elif [ ! -f $d/diverged.json ]; then FAIL=1; fi
  done
else log "resnet gate not passed: no ResNet runs"; FAIL=1; fi
log "EXTRA DONE fail=$FAIL"
