#!/usr/bin/env bash
# Tier 4, hybrid (rev 2 after 3 reviewers, 2026-12-16): joint encoder fine-tune from V0, 10 epochs.  bash job_tier4.sh <root> <jobdir>
#   0 preflight: every input file present (fatal)   1 GPU-vs-CPU gradient gates (fatal)   2 smoke: 6 + 4 steps of pc and bp with
#   a resume check, end evaluation on slices (fatal)   3 V0 baseline (probes of both encoders, gate references)   4 runs, each
#   retried once (it resumes), BP-rule arms first in every seed: bp, ctrl (seed 0 only: with encoder lr 0 the encoders do not
#   depend on the predictor or the seed), bpfpc, then pc; seeds 0, 1, then 2 (stop the machine any time after seed 1).
#   EARLY STOP (pre-registered, user 2026-12-16): after seed 0's bp, ctrl and bpfpc, if |d_bpfpc - d_ctrl| < 0.005 on the
#   target-encoder linear probe, no PC run is made and the reading is "uninformative".   5 summary -> tier4_summary.json
#
# Pre-registered reading (fixed 2026-12-16 before any result; amended after the design review, same day, before any result):
#   d_X,s = linear-probe accuracy of arm X's target encoder after the run - V0's (same code, full 10k test), seed s.
#   Seeds used: those finished by pc, bp and bpfpc (at least 2, else INCOMPLETE); ctrl is one run (seed 0).
#   tol = max(0.01, largest within-arm seed spread).
#   DECIDING comparison (amended 2026-12-16 at the user's review, before any result): pc vs bpfpc, the same start predictor
#   (PC's stage-A predictor) and the same batches, only the credit rule differs.  pc vs bp is reported as secondary.
#   Informative only if |mean d_bpfpc - d_ctrl| > tol; otherwise "uninformative: BP's own credit does not move the probe
#   beyond the frozen-encoder control" and nothing is claimed about PC.
#   Delta_s = d_pc,s - d_bpfpc,s (paired):
#     mean Delta > tol and every Delta_s > 0  -> "PC's credit improves the encoder more than BP's"
#     |mean Delta| <= tol                      -> "no difference larger than tol between PC's and BP's credit was detected"
#     mean Delta < -tol and every Delta_s < 0 -> "PC's credit trains the encoder less than BP's", qualified against the control
#                                                (e = d_pc - d_ctrl: > tol improves it / < -tol degrades it / else control level)
#     otherwise                                -> "mixed across seeds"
#   A diverged or collapsed pc seed -> "PC's credit destabilises the encoder".  Same rule reported for: pc vs bp (secondary),
#   centred kNN, and the context encoder; the target-encoder linear probe decides.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); J=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$J/sequence.txt"; O=runs_vit/tier4; mkdir -p $O; FAIL=0
log() { echo "$(date '+%m-%d %H:%M') [tier4] $*" | tee -a "$L"; }
exec 8>$O/.job.lock; flock -n 8 || { log "another tier4 job is running"; exit 9; }
log "start at $(git rev-parse --short HEAD) on $(hostname); $(nvidia-smi --query-gpu=name --format=csv,noheader); dirty: $(git status --porcelain -uno | wc -l)"
miss=0
for f in runs_vit/v0_d6_s0/{v0_report.json,context_encoder.eqx,target_encoder.eqx} ../data/cifar10/cifar-10-batches-py/{data_batch_1,data_batch_2,data_batch_3,data_batch_4,data_batch_5,test_batch}; do
  [ -f "$f" ] || { log "missing $f"; miss=1; }; done
for s in 0 1; do for src in bp_d10_lr3e-3_e25_full_s$s epc_alm_blk4_d10_lr3e-3_e25_full_s${s}_T20g12; do for f in report.json predictor.eqx; do   # seed 2 optional
  [ -f runs_vit/stageA/$src/$f ] || { log "missing stageA/$src/$f"; miss=1; }; done; done; done
[ $miss -eq 0 ] || exit 7
if [ ! -f $O/gate_stageA.ok ]; then              # passed once at this commit's training code: not repeated on relaunch
  ARCH=vit bash job_stageA.sh "$P" "$J" gpugate 10; rc=$?; log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4; touch $O/gate_stageA.ok
fi
if [ ! -f $O/gate_joint.ok ]; then                # the joint path (input credit, encoder VJP): BP = autodiff, GPU = CPU
  G=$O/gate_joint; rm -rf $G
  $PY -W ignore gate_joint.py run "$P" $G/gpu > "$J/gate_joint.log" 2>&1 && ( JAX_PLATFORMS=cpu XLA_FLAGS= $PY -W ignore gate_joint.py run "$P" $G/cpu >> "$J/gate_joint.log" 2>&1 ) \
    && $PY gate_joint.py compare $G/gpu $G/cpu >> "$J/gate_joint.log" 2>&1; rc=$?; log "joint gate rc=$rc"; [ $rc -eq 0 ] || exit 4; touch $O/gate_joint.ok
fi
for a in bp pc; do                               # smoke: 6 steps, then resume to 10 in the same directory
  [ -f $O/smoke_$a/.ok ] && continue
  rm -rf $O/smoke_$a; $PY -W ignore train_joint.py --arm $a --seed 0 --max-steps 6 --root "$P" --out $O/smoke_$a > "$J/smoke_$a.log" 2>&1 || { log "smoke $a failed"; exit 5; }
  rm -f $O/smoke_$a/report.json; $PY -W ignore train_joint.py --arm $a --seed 0 --max-steps 10 --root "$P" --out $O/smoke_$a >> "$J/smoke_$a.log" 2>&1 || { log "smoke $a (resume) failed"; exit 5; }
  grep -q "RESUME at step 6" "$J/smoke_$a.log" || { log "smoke $a: no resume at step 6"; exit 6; }
  touch $O/smoke_$a/.ok; log "smoke $a ok: $(grep RESULT "$J/smoke_$a.log" | tail -1)"
done
[ -f $O/baseline/baseline.json ] || { $PY -W ignore train_joint.py --baseline --root "$P" --out $O/baseline > "$J/baseline.log" 2>&1; log "baseline rc=$?"; }
dlin() { $PY -c "import json,sys; b=json.load(open('$O/baseline/baseline.json'))['probe_target_v0']['linear']; print(json.load(open('$O/'+sys.argv[1]+'/report.json'))['probe_target']['linear'] - b)" "$1" 2>/dev/null; }
for s in 0 1 2; do
  if [ $s = 2 ] && ! { [ -f runs_vit/stageA/bp_d10_lr3e-3_e25_full_s2/predictor.eqx ] && [ -f runs_vit/stageA/epc_alm_blk4_d10_lr3e-3_e25_full_s2_T20g12/predictor.eqx ]; }; then
    log "seed 2 inputs not present: seed 2 skipped (optional)"; break; fi
  for a in bp ctrl bpfpc pc; do
  [ $a = ctrl ] && [ $s != 0 ] && continue
  d=$O/${a}_s$s
  if [ $a = pc ] && [ $s = 0 ]; then              # pre-registered early stop
    E=$($PY -c "import sys; a, b = float(sys.argv[1]), float(sys.argv[2]); print(1 if abs(a - b) < 0.005 else 0)" "$(dlin bpfpc_s0)" "$(dlin ctrl_s0)" 2>/dev/null)
    log "early-stop check: d_bpfpc_s0 $(dlin bpfpc_s0) d_ctrl $(dlin ctrl_s0) -> stop=${E:-?}"
    [ "${E:-}" = 1 ] && { log "EARLY STOP: BP's own credit does not move the probe beyond the control; no PC run (uninformative)"; touch $O/EARLY_STOP; break 2; }
    [ -z "${E:-}" ] && { log "early-stop check could not be made (bpfpc_s0 or ctrl_s0 missing): stopping"; FAIL=1; break 2; }
  fi
  for try in 1 2; do
    [ -f $d/report.json ] && break; [ -f $d/diverged.json ] && { log "skip $a s$s: diverged"; break; }
    $PY -W ignore train_joint.py --arm $a --seed $s --root "$P" --out $d >> $d.log 2>&1; rc=$?; log "train $a s$s try $try rc=$rc $(grep RESULT $d.log | tail -1)"
    [ $rc -eq 0 ] || [ $rc -eq 3 ] && break
  done
  [ -f $d/report.json ] || [ -f $d/diverged.json ] || FAIL=1
done; done
[ -f $O/baseline/baseline.json ] || { $PY -W ignore train_joint.py --baseline --root "$P" --out $O/baseline >> "$J/baseline.log" 2>&1; log "baseline retry rc=$?"; }
$PY - $O "$J" >> "$L" 2>&1 <<'PYX'
import json, math, os, sys
import numpy as np
O, J = sys.argv[1:]; B = json.load(open(f"{O}/baseline/baseline.json")); ARMS = ("pc", "bp", "ctrl", "bpfpc")
out = {"v0_target": B["probe_target_v0"], "v0_context": B["probe_context_v0"], "runs": {}, "readings": {}}
st = {}
for a in ARMS:
    for s in (0, 1, 2):
        d = f"{O}/{a}_s{s}"
        if os.path.exists(d + "/report.json"):
            r = json.load(open(d + "/report.json")); st[(a, s)] = "done"
            out["runs"][f"{a}_s{s}"] = {"status": "done", "steps": r["steps"], **{f"{w}_{m}": r[f"probe_{w}"][m] - B[f"probe_{w}_v0"][m] for w in ("target", "context") for m in ("linear", "knn_centred")},
                                        "eff_rank_target": r["probe_target"]["eff_rank"], "cka_tenc_v0": r["cka_tenc_v0_end"], "disp_enc_end": r["log"][-1]["disp_enc"],
                                        "enc_cos_bp_median": float(np.median([x["enc_cos_bp"] for x in r["log"]])), "clean_nmse_secondary": r["suite_secondary"]["clean"]["nmse"]}
        elif os.path.exists(d + "/diverged.json"):
            st[(a, s)] = "diverged"; out["runs"][f"{a}_s{s}"] = {"status": "diverged", **json.load(open(d + "/diverged.json"))}
R3 = ("pc", "bp", "bpfpc")
seeds = [s for s in (0, 1, 2) if all(st.get((a, s)) in ("done", "diverged") for a in R3)]
out["seeds_used"] = seeds; out["early_stop"] = os.path.exists(f"{O}/EARLY_STOP")
def reading(key):
    if out["early_stop"]: return {"verdict": "uninformative (pre-registered early stop after seed 0)"}
    if st.get(("ctrl", 0)) != "done": return {"verdict": "NO READING (control missing or diverged)"}
    if len(seeds) < 2: return {"verdict": "INCOMPLETE"}
    if any(st[("pc", s)] == "diverged" for s in seeds): return {"verdict": "PC's credit destabilises the encoder (diverged or collapsed)"}
    if any(st[(a, s)] != "done" for a in R3 for s in seeds): return {"verdict": "NO READING (a BP arm diverged)", "status": {f"{a}_s{s}": st[(a, s)] for a in R3 for s in seeds}}
    d = {a: [out["runs"][f"{a}_s{s}"][key] for s in seeds] for a in R3}; ctrl = out["runs"]["ctrl_s0"][key]
    mean = {**{a: float(np.mean(v)) for a, v in d.items()}, "ctrl": ctrl}
    tol = max([0.01] + [max(v) - min(v) for v in d.values()])
    res = {"d": d, "mean": mean, "tol": tol}
    if abs(mean["bpfpc"] - mean["ctrl"]) <= tol:
        return {**res, "verdict": "uninformative: BP's own credit does not move the probe beyond the frozen-encoder control"}
    def cmp(x, y, nx, ny):
        D = [a - b for a, b in zip(d[x], d[y])]; m = float(np.mean(D))
        if m > tol and all(v > 0 for v in D): return f"{nx} improves the encoder more than {ny}"
        if abs(m) <= tol: return f"no difference larger than tol between {nx} and {ny} was detected"
        if m < -tol and all(v < 0 for v in D):
            e = mean[x] - mean["ctrl"]
            return f"{nx} trains the encoder less than {ny}, " + ("but improves it relative to the control" if e > tol else "and degrades it relative to the control" if e < -tol else "leaving it at the control's level")
        return "mixed across seeds"
    return {**res, "verdict": cmp("pc", "bpfpc", "PC's credit", "BP's (same start predictor)"), "secondary_pc_vs_bp": cmp("pc", "bp", "PC's credit", "BP's from its own predictor")}
for key in ("target_linear", "target_knn_centred", "context_linear", "context_knn_centred"):
    out["readings"][key] = {**reading(key), "decides": key == "target_linear"}
json.dump(out, open(f"{J}/tier4_summary.json", "w"), indent=1)
print("TIER4 READING", json.dumps({k: v["verdict"] for k, v in out["readings"].items()}))
sys.exit(0 if len(seeds) >= 2 or out["early_stop"] else 1)
PYX
[ $? -eq 0 ] || FAIL=1
log "TIER4 DONE fail=$FAIL"; exit $FAIL
