#!/usr/bin/env bash
# Runs on a rented GPU next to its stage-A job.  Every 15 min: commit run RESULTS (reports, per-image eval, final weights,
# logs; no training checkpoints) to <repo>/<name>/ on main, and force-push the latest checkpoints of unfinished runs to
# branch ckpt-<name> (a single commit, no history).  The deploy key can write only to the backup repo.  Stops after the
# stage job's sequence log ends.   bash backup_push.sh <name> <path to the stage job's sequence.txt>
# 2026-12-17: generalised for tier 4: SUB = the runs_vit subfolder (default stageA), DONE = the end-of-job pattern, the whole job
# folder (logs, summaries) is mirrored to <name>/logs, files > 95 MB are split (GitHub's limit is 100 MB), a failed clone is
# retried every cycle (so the loop can start before the deploy key is added), PORT 443 if port 22 is blocked.
set +e; set -u
NAME=$1; SEQ=$2; REPO=${REPO:-git@github.com:YashNagraj75/pc_predictor-runs.git}; Q=${Q:-$HOME/pc_predictor/Q1-PhaseA}
B=${B:-$HOME/runs_backup}; C=${C:-$HOME/runs_ckpt}; EVERY=${EVERY:-900}; JOBDIR=$(pwd)
SUB=${SUB:-stageA}; DONE=${DONE:-ALL STAGES DONE|STOPPED}; PORT=${PORT:-22}
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -i $HOME/.ssh/pcp_runs_deploy -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -p $PORT}"
log() { echo "$(date '+%m-%d %H:%M') $*" >> "$JOBDIR/backup_log.txt"; }
G() { git -c user.name="$NAME-backup" -c user.email=noreply@users.noreply.github.com "$@"; }
split_big() {                                  # files > 95 MB -> <file>.partNN (cat them back in order)
  find "$1" -type f -size +95M ! -name '*.part[0-9][0-9]' | while IFS= read -r f; do split -b 90M -d "$f" "$f.part" && rm -f "$f"; done
}
sync_results() {
  [ -d $B/.git ] || git clone -q $REPO $B || { log "clone failed (deploy key added yet?)"; return 1; }
  mkdir -p $B/$NAME/$SUB $B/$NAME/logs
  rsync -a --exclude 'ckpt*.eqx' --exclude 'gpu_gate_*' --exclude '.gpu.lock' --exclude '.job.lock' --exclude '.fail_*' $Q/runs_vit/$SUB/ $B/$NAME/$SUB/
  rsync -a --exclude '*.npy' --exclude '*.npz' "$(dirname "$SEQ")/" $B/$NAME/logs/ 2>/dev/null; cp $Q/stageA_status.txt $B/$NAME/logs/ 2>/dev/null
  split_big $B/$NAME
  ( cd $B && G add -A $NAME && { G diff --cached --quiet || G commit -q -m "$NAME $(date '+%m-%d %H:%M')"; }
    for i in 1 2 3; do G pull -q --rebase origin main && git push -q origin HEAD:main && exit 0; sleep 20; done; exit 1 )
}
push_ckpts() {
  rm -rf $C; mkdir -p $C; local n=0 d t
  for d in $Q/runs_vit/$SUB/*/; do
    [ -f $d/ckpt.eqx ] && [ ! -f $d/report.json ] && [ ! -f $d/diverged.json ] || continue
    t=$C/$(basename $d); mkdir -p $t; cp $d/ckpt.eqx $d/ckpt_prev.eqx $d/train_log.json $t/ 2>/dev/null; n=$((n + 1))
  done
  [ $n -gt 0 ] || return 0
  split_big $C
  ( cd $C && git init -q && G add -A && G commit -q -m "latest checkpoints of $n unfinished run(s), $NAME $(date '+%m-%d %H:%M')" \
    && git push -q -f $REPO HEAD:refs/heads/ckpt-$NAME )
}
log "start: $NAME -> $REPO"
while :; do
  sync_results && log "results pushed" || log "results push FAILED"
  push_ckpts || log "checkpoint push FAILED"
  if grep -qE "$DONE" "$SEQ" 2>/dev/null; then sleep 30; sync_results; log "stage job ended, final push: $(tail -1 $SEQ)"; exit 0; fi
  sleep $EVERY
done
