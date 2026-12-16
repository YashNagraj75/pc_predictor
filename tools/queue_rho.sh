#!/usr/bin/env bash
# Start the rho ablation on the A4000 as soon as tier 1 has finished (review rho ORCH, 2026-12-16).  Run in its own tmux window:
#   bash queue_rho.sh <root> <pinned_sha> <rho_jobdir>
# Waits on tier 1's job lock (held by job_tier1.sh and every child it started), then for the GPU lock (up to 1 h), checks the
# checkout is clean, moves it to <pinned_sha> (never while tier 1 runs), and runs job_rho.sh.  Starts whatever tier 1's exit
# code was (job_rho's own gate and smoke are fatal).  Keep this script outside the checkout (it is copied to ~/).
set -u
R=$(readlink -f "$1"); SHA="$2"; J="$3"; mkdir -p "$J"; Q="$J/queue.log"
log() { echo "$(date '+%m-%d %H:%M') [queue] $*" | tee -a "$Q"; }
pgrep -f "bash .*job_tier1.sh" > /dev/null || log "note: no job_tier1.sh process found (starting once its lock is free)"
log "waiting for tier 1 (runs_vit/tier1/.job.lock)"
flock "$R/Q1-PhaseA/runs_vit/tier1/.job.lock" true
log "tier 1 finished: $(tail -1 "$HOME/scratch/jobs/tier1_1216/sequence.txt" 2>/dev/null)"
flock -w 3600 "$R/Q1-PhaseA/runs_vit/stageA/.gpu.lock" true || log "GPU lock still held after 1 h; starting anyway (job_rho waits for it)"
cd "$R" || exit 2
[ -z "$(git status --porcelain --untracked-files=no)" ] || { log "checkout has tracked changes: not starting"; exit 1; }
timeout 600 git fetch -q https://github.com/YashNagraj75/pc_predictor.git main && git checkout -q --detach "$SHA" \
  && [ "$(git rev-parse HEAD)" = "$SHA" ] || { log "could not check out $SHA: not starting"; exit 1; }
log "checkout at $SHA; starting job_rho.sh"
bash "$R/Q1-PhaseA/job_rho.sh" "$R" "$J" 2>&1 | tee -a "$J/console.log"; rc=${PIPESTATUS[0]}
log "job_rho exit $rc"; exit $rc
