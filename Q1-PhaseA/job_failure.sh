#!/usr/bin/env bash
# Why standard PC fails early (failure_prereg.md).   bash job_failure.sh <root> <jobdir>     Resumable: finished arms are skipped.
set -u; P=$(readlink -f "$1"); mkdir -p "$2"; J=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
L=$J/sequence.txt; O=runs_vit/failure; mkdir -p $O; log() { echo "$(date '+%m-%d %H:%M') [failure] $*" | tee -a "$L" >&2; }
exec 8>$O/.job.lock; flock -n 8 || { log "already running"; exit 9; }
log "start at $(git rev-parse --short HEAD); waiting for the GPU"; exec 9>>runs_vit/stageA/.gpu.lock; flock 9; log "GPU lock taken"
go() { n=$1; shift; for try in 1 2; do "$P/.venv/bin/python" -W ignore failure_study.py "$@" >> $J/$n.log 2>&1; rc=$?; log "$n try $try rc=$rc"; [ $rc -eq 0 ] && return 0; sleep 60; done; return 1; }
go vit_s0 run $O --seed 0
go budget_s0 budget $O --seed 0
go vit_s1 run $O --seed 1
go resnet_s0 run $O --seed 0 --arch resnet --arms bp,std,both,ours
log "FAILURE JOB DONE"
