#!/usr/bin/env bash
# Collapse study step 3 (collapse_prereg.md, amendment 2).   bash job_collapse_branch.sh <tiny root> <jobdir> <main root> <events.jsonl>
set -u; P=$(readlink -f "$1"); J=$(readlink -f "$2"); M=$(readlink -f "$3"); E=$4; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
L=$J/sequence.txt; log() { echo "$(date '+%m-%d %H:%M') [branch] $*" | tee -a "$L" >&2; }; R=runs_vit/tiny
log "waiting for the GPU lock"; exec 9>>$M/Q1-PhaseA/runs_vit/stageA/.gpu.lock; flock 9; log "GPU lock taken"
for b in control C S B M L G; do
  for try in 1 2; do grep -q DONE $J/$b.jsonl 2>/dev/null && break
    "$P/.venv/bin/python" -W ignore collapse_branch.py $R/pc_T20_s1 $J --start 2570 --end 2710 --branches $b >> $J/$b.log 2>&1; log "$b try $try rc=$? $(grep 'first loss' $J/$b.log | tail -1)"; done
done
log "BRANCH JOB DONE"
