#!/usr/bin/env bash
# Encoder repair test at T = 10, g = 4 (repair10_prereg.md), on the lab's A4000.
#   bash job_tier4r10.sh check <root> <jobdir>                        joint gate (CPU, then GPU) and smokes, in the next free GPU slot
#   bash job_tier4r10.sh run   <root> <jobdir> <tiny root> <tiny10 jobdir>   waits until the three Tiny T10 seeds are done, then queues on the GPU lock
# Resumable: finished or diverged runs are skipped.
set +e; set -u
MODE=$1; mkdir -p "$3" || exit 2; P=$(readlink -f "$2"); J=$(readlink -f "$3"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$J/sequence.txt"; O=runs_vit/tier4r10; mkdir -p $O; LOCK=runs_vit/stageA/.gpu.lock
X="--damage-blocks 2 --freeze-target 1 --lr-enc 5e-4 --T 10 --gn-iters 4 --log-every 50"; W="--watch-every 10"
log() { echo "$(date '+%m-%d %H:%M') [repair10 $MODE] $*" | tee -a "$L"; }
exec 8>$O/.$MODE.lock; flock -n 8 || { log "already running"; exit 9; }
trap 'tail -1 "$L" 2>/dev/null | grep -q "REPAIR10 $MODE DONE" || log "REPAIR10 $MODE DONE fail=1 (ended early)"' EXIT
log "start at $(git rev-parse --short HEAD), dirty files: $(git status --porcelain -uno 2>/dev/null | wc -l)"
if [ $MODE = check ]; then
  G=$O/gate_joint; rm -rf $G
  JAX_PLATFORMS=cpu XLA_FLAGS= nice -n 10 $PY -W ignore gate_joint.py run "$P" $G/cpu > "$J/gate_joint.log" 2>&1 || { log "gate: CPU part failed"; exit 4; }
  log "gate: CPU part done; waiting for the GPU"; exec 9>>$LOCK; flock 9; log "GPU lock taken"
  $PY -W ignore gate_joint.py run "$P" $G/gpu >> "$J/gate_joint.log" 2>&1 || { log "gate: GPU part failed"; exit 4; }
  $PY gate_joint.py compare $G/gpu $G/cpu >> "$J/gate_joint.log" 2>&1
  $PY - "$J/gate_joint.log" >> "$L" 2>&1 <<'PYX' || { log "joint gate FAILED"; exit 4; }
import re, sys                                    # same rule as job_tier4r.sh: BP exact, PC sane (tier4_gate_deviation.md)
t = open(sys.argv[1]).read(); g = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"^(\w+): GPU vs CPU rel ([-0-9.e+]+) cos ([-0-9.e+]+)", t, re.M)}
b = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"^BP (\w+) vs grad\(loss_fn\): cos ([-0-9.e+]+) ratio ([-0-9.e+]+)", t, re.M)}
need = {"bp_enc", "bp_pred", "pc_enc", "pc_pred", "ref_enc", "ref_pred"}; bad = sorted(need - set(g)) + sorted({"enc", "pred"} - set(b))
bad += [f"BP {k} vs loss_fn {v}" for k, v in b.items() if not (v[0] > 0.9999 and abs(v[1] - 1) < 1e-3)]
bad += [f"{k} rel {v[0]:.1e}" for k, v in g.items() if not k.startswith("pc_") and v[0] >= 1e-4]
bad += [f"{k} sanity rel {v[0]:.1e} cos {v[1]:.4f}" for k, v in g.items() if k.startswith("pc_") and not (v[0] < 0.2 and v[1] > 0.99)]
print("   joint gate (BP exact, PC sane)", "PASS" if not bad else f"FAIL {bad}", g); sys.exit(0 if not bad else 1)
PYX
  rm -rf $G; touch $O/gate_joint.ok
  for a in pc bpfpc; do w=""; [ $a = pc ] && w="--watch-every 2"; d=$O/smoke_$a; rm -rf $d
    $PY -W ignore train_joint.py --arm $a --seed 0 $X $w --max-steps 4 --root "$P" --out $d > "$J/smoke_$a.log" 2>&1 || { log "smoke $a failed"; exit 5; }
    if [ $a = pc ]; then rm -f $d/report.json; $PY -W ignore train_joint.py --arm $a --seed 0 $X $w --max-steps 8 --root "$P" --out $d >> "$J/smoke_$a.log" 2>&1 || { log "smoke $a (resume) failed"; exit 5; }
      grep -q "RESUME at step 4" "$J/smoke_$a.log" && [ $(ls $d/watch | wc -l) = 4 ] || { log "smoke $a: resume or snapshots wrong"; exit 6; }; fi
    $PY -c "
import json, math; r = json.load(open('$d/report.json')); l = r['log']; assert all(math.isfinite(x['loss']) for x in l) and (r['cfg']['T'], r['cfg']['gn_iters']) == (10, 4) and '_T10g4' in r['source_predictor'] and r['feat_mse_ctx_v0_start'] >= 0.5
print('   SMOKE $a ok: loss', [round(x['loss'], 3) for x in l], 'damage', round(r['feat_mse_ctx_v0_start'], 2), 'credit cos at start', r['align_start'], 'peak GiB', l[-1]['peak_gib'], 'sec', [x['sec'] for x in l])" >> "$L" 2>&1 || { log "smoke $a: check failed"; exit 5; }
    log "smoke $a ok; snapshots $(du -sh $d/watch 2>/dev/null | cut -f1)"; rm -rf $d/watch
  done
  touch $O/smoke.ok; log "REPAIR10 $MODE DONE fail=0"; exit 0
fi
TR=$(readlink -f "$4")/Q1-PhaseA/runs_vit/tiny; TJ=$(readlink -f "$5")
[ -f $O/gate_joint.ok ] && [ -f $O/smoke.ok ] || log "gate and smoke not done yet; they must be before the GPU is taken"
until [ -f $TR/pc_T10g4_s2/report.json ] || [ -f $TR/pc_T10g4_s2/diverged.json ] || grep -q "TINY10 DONE" "$TJ/sequence.txt"; do sleep 60; done
sleep 300; log "Tiny T10 seeds done; queued on the GPU lock behind the running job"     # 300 s: the replay takes the lock first
exec 9>>$LOCK; flock 9; log "GPU lock taken"
[ -f $O/gate_joint.ok ] && [ -f $O/smoke.ok ] || { log "no gate or smoke: stopping"; exit 7; }
fail=0
for s in 0 1 2; do
  [ -f runs_vit/cheap/epc_alm_blk4_d10_lr3e-3_e25_full_s${s}_T10g4/predictor.eqx ] || { log "T10 predictor of seed $s missing: seed skipped"; fail=1; continue; }
  for a in bpfpc pc; do d=$O/${a}_s$s; w=""; [ $a = pc ] && w="$W"
    for try in 1 2 3; do
      { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } && break
      $PY -W ignore train_joint.py --arm $a --seed $s $X $w --root "$P" --out $d >> $d.log 2>&1; rc=$?; log "$a s$s try $try rc=$rc $(grep RESULT $d.log | tail -1)"
      [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 60
    done
    { [ -f $d/report.json ] || [ -f $d/diverged.json ]; } || fail=1
    if [ $a = pc ]; then if $PY repair10_summary.py $O /dev/null stable $a $s; then rm -rf $d/watch; log "pc s$s stable, snapshots deleted"; else log "pc s$s UNSTABLE or unfinished, snapshots kept ($(du -sh $d/watch 2>/dev/null | cut -f1))"; fi; fi
  done
  $PY repair10_summary.py $O "$J/repair10_summary.json" >> "$L" 2>&1
done
log "REPAIR10 $MODE DONE fail=$fail"; exit $fail
