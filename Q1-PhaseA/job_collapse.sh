#!/usr/bin/env bash
# Replay of the collapsing CIFAR-10 seed 1 with snapshots (collapse_prereg.md, step 1).   bash job_collapse.sh <root> <jobdir>
#   Waits in line for the lab machine's GPU lock, so it starts when the run that holds it ends.  Not resumed mid-way on purpose: a restart
#   continues exactly from the last epoch checkpoint.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$JOBDIR/sequence.txt"; B=runs_vit/collapse; LOCK=runs_vit/stageA/.gpu.lock; mkdir -p $B; d=$B/replay_s1
log() { echo "$(date '+%m-%d %H:%M') [collapse] $*" | tee -a "$L" >&2; }
trap 'tail -1 "$L" 2>/dev/null | grep -q "COLLAPSE DONE" || log "COLLAPSE DONE fail=1 (ended early)"' EXIT
log "queued at $(git rev-parse --short HEAD), dirty files: $(git status --porcelain --untracked-files=no | wc -l); $(df -h . | tail -1 | awk '{print $4}') free"
for try in 1 2 3; do
  [ -f $d/report.json ] && break
  flock $LOCK bash -c "echo \"\$(date '+%m-%d %H:%M') [collapse] GPU lock taken, try $try\" >> '$L'; exec $PY -W ignore train_pred_vit.py --arm epc_alm_blk4 --depth 10 --lr 3e-3 --epochs 25 --split full --seed 1 --T 20 --gn-iters 12 --max-steps 1450 --watch-from 1180 --watch-every 10 --out $d" >> $d.log 2>&1; rc=$?; log "replay try $try rc=$rc"
  [ $rc -eq 0 ] || sleep 60
done
$PY - "$d.log" runs_vit/stageA/epc_alm_blk4_d10_lr3e-3_e25_full_s1_T20g12/report.json >> "$L" 2>&1 <<'X'
import json, sys
a = {r["step"]: r for r in (json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"step"'))}; b = {r["step"]: r for r in json.load(open(sys.argv[2]))["log"]}
s = [x for x in sorted(set(a) & set(b)) if x <= 1400]; same = [all(a[x][k] == b[x][k] for k in ("loss", "cos_bp", "gain_med")) for x in s]
print("REPLAY steps", s, "exact", same, "| losses", [round(a[x]["loss"], 4) for x in sorted(a)], "| collapsed", any(r["loss"] > 0.35 for x, r in a.items() if x > 400))
X
log "COLLAPSE DONE fail=0; snapshots $(ls $d/watch 2>/dev/null | wc -l)"
