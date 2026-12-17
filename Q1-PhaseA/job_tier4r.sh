#!/usr/bin/env bash
# Tier 4 REPAIR TEST (2026-12-17; user choices: frozen intact V0 targets, last 2 of 6 context-encoder blocks re-initialised,
# 3 reviewers, A6000).  bash job_tier4r.sh <root> <jobdir>       Resumable; finished / diverged runs are skipped.
# Why: the plain fine-tune (job_tier4.sh) was uninformative: BP's own credit did not move a converged encoder.  Here the
# encoder is damaged first, so each credit rule has something measurable to repair.
#   Every arm: V0 encoders, the last 2 context-encoder blocks re-initialised (key 1000 + seed, identical across the arms of a
#   seed), targets from the intact V0 target encoder throughout, 10 epochs, lr_enc 5e-4 (V0's peak lr: fresh blocks),
#   lr_pred 1e-3, 1 warm-up epoch, cosine.
#   Arms: bpfpc (BP credit, PC stage-A predictor)  pc (PC credit, same predictor)  bp (BP credit, BP predictor; secondary).
#   Order per seed: bpfpc, pc, bp; seeds 0, 1, then 2 (optional; stop the machine any time after seed 1).
#   0 preflight   1 GPU gates (stage A; joint path: same code as tier 4, recorded deviation applies)   2 smoke with resume
#   3 runs   4 summary -> tier4r_summary.json
#
# PRE-REGISTERED READING (fixed 2026-12-17 before any result):
#   r_X,s = linear-probe accuracy of arm X's CONTEXT encoder after the run - the damaged context encoder's before it (same
#   code, full 10k test; start probe cached per run).  Seeds used: those finished by pc and bpfpc (>= 2, else INCOMPLETE).
#   tol = max(0.01, largest within-arm seed spread of r over pc and bpfpc).
#   EARLY STOP: after seed 0's bpfpc, if r_bpfpc,0 < 0.01 (BP's own credit does not repair 1 point), no PC run is made and
#   the reading is "uninformative: the damage is not repaired by BP's credit in 10 epochs".
#   Informative only if mean r_bpfpc > tol.  DECIDING comparison (same predictor, same damage, same batches; only the credit
#   rule differs): Delta_s = r_pc,s - r_bpfpc,s
#     mean Delta > tol and every Delta_s > 0  -> "PC's credit repairs the encoder more than BP's"
#     |mean Delta| <= tol                      -> "no difference larger than tol between PC's and BP's repair was detected"
#     mean Delta < -tol and every Delta_s < 0 -> "PC's credit repairs the encoder less than BP's" (+ the fraction of BP's
#                                                repair it achieves, mean r_pc / mean r_bpfpc)
#     otherwise                                -> "mixed across seeds"
#   A diverged or collapsed pc seed -> "PC's credit destabilises the encoder during repair".
#   Reported, not deciding: the same rule on centred kNN; pc vs bp; fraction of the damage repaired (end - start) /
#   (V0 - start); encoder displacement, CKA of context features to V0's, PC-vs-BP credit cosines through training.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); J=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$J/sequence.txt"; O=runs_vit/tier4r; mkdir -p $O; FAIL=0
X="--damage-blocks 2 --freeze-target 1 --lr-enc 5e-4"
log() { echo "$(date '+%m-%d %H:%M') [tier4r] $*" | tee -a "$L"; }
exec 8>$O/.job.lock; flock -n 8 || { log "another tier4r job is running"; exit 9; }
log "start at $(git rev-parse --short HEAD) on $(hostname); $(nvidia-smi --query-gpu=name --format=csv,noheader); dirty: $(git status --porcelain -uno | wc -l)"
miss=0
for f in runs_vit/v0_d6_s0/{v0_report.json,context_encoder.eqx,target_encoder.eqx} ../data/cifar10/cifar-10-batches-py/{data_batch_1,data_batch_2,data_batch_3,data_batch_4,data_batch_5,test_batch}; do
  [ -f "$f" ] || { log "missing $f"; miss=1; }; done
for s in 0 1; do for src in bp_d10_lr3e-3_e25_full_s$s epc_alm_blk4_d10_lr3e-3_e25_full_s${s}_T20g12; do for f in report.json predictor.eqx; do
  [ -f runs_vit/stageA/$src/$f ] || { log "missing stageA/$src/$f"; miss=1; }; done; done; done
[ $miss -eq 0 ] || exit 7
if [ ! -f $O/gate_stageA.ok ]; then
  ARCH=vit bash job_stageA.sh "$P" "$J" gpugate 10; rc=$?; log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4; touch $O/gate_stageA.ok
fi
if [ ! -f $O/gate_joint.ok ]; then                # joint path, with the recorded deviation for PC (tier4_gate_deviation.md)
  G=$O/gate_joint; rm -rf $G
  $PY -W ignore gate_joint.py run "$P" $G/gpu > "$J/gate_joint.log" 2>&1 && ( JAX_PLATFORMS=cpu XLA_FLAGS= $PY -W ignore gate_joint.py run "$P" $G/cpu >> "$J/gate_joint.log" 2>&1 ) \
    && $PY gate_joint.py compare $G/gpu $G/cpu >> "$J/gate_joint.log" 2>&1; rc=$?; log "joint gate rc=$rc (BP must pass; PC under the recorded deviation)"
  $PY - "$J/gate_joint.log" <<'PYX' || exit 4
import re, sys
t = open(sys.argv[1]).read(); bad = [l for l in t.splitlines() if "GPU vs CPU" in l and not l.startswith("pc_") and float(re.search(r"rel ([0-9.e+-]+)", l).group(1)) >= 1e-4]
ok = "BP enc vs grad(loss_fn): cos 1.0000000" in t and "BP pred vs grad(loss_fn): cos 1.0000000" in t and not bad
print("BP joint gate", "PASS" if ok else f"FAIL {bad}"); sys.exit(0 if ok else 1)
PYX
  touch $O/gate_joint.ok
fi
for a in bpfpc pc; do                             # smoke: 6 steps, then resume to 10, on slices
  [ -f $O/smoke_$a/.ok ] && continue
  rm -rf $O/smoke_$a; $PY -W ignore train_joint.py --arm $a --seed 0 $X --max-steps 6 --root "$P" --out $O/smoke_$a > "$J/smoke_$a.log" 2>&1 || { log "smoke $a failed"; exit 5; }
  rm -f $O/smoke_$a/report.json; $PY -W ignore train_joint.py --arm $a --seed 0 $X --max-steps 10 --root "$P" --out $O/smoke_$a >> "$J/smoke_$a.log" 2>&1 || { log "smoke $a (resume) failed"; exit 5; }
  grep -q "RESUME at step 6" "$J/smoke_$a.log" || { log "smoke $a: no resume at step 6"; exit 6; }
  touch $O/smoke_$a/.ok; log "smoke $a ok: $(grep RESULT "$J/smoke_$a.log" | tail -1)"
done
rlin() { $PY -c "import json,sys; r=json.load(open('$O/'+sys.argv[1]+'/report.json')); print(r['probe_context']['linear'] - r['probe_context_start']['linear'])" "$1" 2>/dev/null; }
for s in 0 1 2; do
  if [ $s = 2 ] && ! { [ -f runs_vit/stageA/bp_d10_lr3e-3_e25_full_s2/predictor.eqx ] && [ -f runs_vit/stageA/epc_alm_blk4_d10_lr3e-3_e25_full_s2_T20g12/predictor.eqx ]; }; then
    log "seed 2 inputs not present: seed 2 skipped (optional)"; break; fi
  for a in bpfpc pc bp; do
    d=$O/${a}_s$s
    if [ $a = pc ] && [ $s = 0 ]; then            # pre-registered early stop
      R=$(rlin bpfpc_s0); log "early-stop check: r_bpfpc_s0 = ${R:-?}"
      [ -z "$R" ] && { log "early-stop check could not be made: stopping"; FAIL=1; break 2; }
      if $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) < 0.01 else 1)" "$R"; then
        log "EARLY STOP: BP's credit does not repair 1 point; no PC run (uninformative)"; touch $O/EARLY_STOP; break 2; fi
    fi
    for try in 1 2; do
      [ -f $d/report.json ] && break; [ -f $d/diverged.json ] && { log "skip $a s$s: diverged"; break; }
      $PY -W ignore train_joint.py --arm $a --seed $s $X --root "$P" --out $d >> $d.log 2>&1; rc=$?
      log "train $a s$s try $try rc=$rc $(grep RESULT $d.log | tail -1)"; [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
    done
    [ -f $d/report.json ] || [ -f $d/diverged.json ] || FAIL=1
  done
done
$PY - $O "$J" >> "$L" 2>&1 <<'PYX'
import json, math, os, sys
import numpy as np
O, J = sys.argv[1:]; ARMS = ("bpfpc", "pc", "bp"); st, runs = {}, {}
for a in ARMS:
    for s in (0, 1, 2):
        d = f"{O}/{a}_s{s}"
        if os.path.exists(d + "/report.json"):
            r = json.load(open(d + "/report.json")); st[(a, s)] = "done"; c0, c1 = r["probe_context_start"], r["probe_context"]
            runs[f"{a}_s{s}"] = {"status": "done", "steps": r["steps"], "r_linear": c1["linear"] - c0["linear"], "r_knn_centred": c1["knn_centred"] - c0["knn_centred"],
                                 "start_linear": c0["linear"], "end_linear": c1["linear"], "cka_ctx_v0_end": r["cka_ctx_v0_end"], "disp_enc_end": r["log"][-1]["disp_enc"],
                                 "enc_cos_bp_median": float(np.median([x["enc_cos_bp"] for x in r["log"]]))}
        elif os.path.exists(d + "/diverged.json"):
            st[(a, s)] = "diverged"; runs[f"{a}_s{s}"] = {"status": "diverged", **json.load(open(d + "/diverged.json"))}
early = os.path.exists(f"{O}/EARLY_STOP"); seeds = [s for s in (0, 1, 2) if all(st.get((a, s)) in ("done", "diverged") for a in ("pc", "bpfpc"))]
def reading(key):
    if early: return {"verdict": "uninformative: the damage is not repaired by BP's credit in 10 epochs (pre-registered early stop)"}
    if len(seeds) < 2: return {"verdict": "INCOMPLETE"}
    if any(st[("pc", s)] == "diverged" for s in seeds): return {"verdict": "PC's credit destabilises the encoder during repair"}
    if any(st[("bpfpc", s)] != "done" for s in seeds): return {"verdict": "NO READING (bpfpc diverged)"}
    d = {a: [runs[f"{a}_s{s}"][key] for s in seeds] for a in ("pc", "bpfpc")}; m = {a: float(np.mean(v)) for a, v in d.items()}
    tol = max([0.01] + [max(v) - min(v) for v in d.values()]); res = {"r": d, "mean": m, "tol": tol}
    if m["bpfpc"] <= tol: return {**res, "verdict": "uninformative: BP's own repair is within tol"}
    D = [x - y for x, y in zip(d["pc"], d["bpfpc"])]; md = float(np.mean(D))
    if md > tol and all(v > 0 for v in D): v = "PC's credit repairs the encoder more than BP's"
    elif abs(md) <= tol: v = "no difference larger than tol between PC's and BP's repair was detected"
    elif md < -tol and all(v_ < 0 for v_ in D): v = f"PC's credit repairs the encoder less than BP's ({m['pc'] / m['bpfpc']:.0%} of BP's repair)"
    else: v = "mixed across seeds"
    return {**res, "delta": D, "verdict": v}
out = {"runs": runs, "seeds_used": seeds, "early_stop": early, "readings": {k: {**reading(k), "decides": k == "r_linear"} for k in ("r_linear", "r_knn_centred")}}
json.dump(out, open(f"{J}/tier4r_summary.json", "w"), indent=1); print("TIER4R READING", json.dumps({k: v["verdict"] for k, v in out["readings"].items()}))
sys.exit(0 if len(seeds) >= 2 or early else 1)
PYX
[ $? -eq 0 ] || FAIL=1
log "TIER4R DONE fail=$FAIL"; exit $FAIL
