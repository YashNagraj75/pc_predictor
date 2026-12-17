#!/usr/bin/env bash
# Tier 4 REPAIR TEST (2026-12-17; user choices: frozen intact V0 targets, last 2 of 6 context-encoder blocks re-initialised,
# 3 reviewers, A6000; rev 2 after the three repair-test reviews).   bash job_tier4r.sh <root> <jobdir>
# Resumable; finished / diverged runs are skipped.  Env: SEEDS (default "0 1 2"), ARMS (default "bpfpc pcenc pc"; add bp).
# Why: the plain fine-tune (job_tier4.sh) was uninformative: BP's own credit did not move a converged encoder.  Here the
# encoder is damaged first, so each credit rule has something measurable to repair.
#   Every arm: V0 encoders, the last 2 context-encoder blocks re-initialised (key 1000 + seed, identical across the arms of a
#   seed), targets from the intact V0 target encoder throughout, 10 epochs, lr_enc 5e-4 for the re-initialised blocks and
#   0.1 x that for the intact ones, lr_pred 1e-3, 1 warm-up epoch, cosine.  All arms start from the PC stage-A predictor:
#     bpfpc  BP trains the predictor, BP's input credit trains the encoder
#     pcenc  BP trains the predictor, PC's input credit trains the encoder   (only the encoder's credit differs from bpfpc)
#     pc     PC trains the predictor, PC's input credit trains the encoder
#     bp     (optional, ARMS) BP throughout from the BP stage-A predictor
#   Order: phase 1 = bpfpc, pcenc for seeds 0, 1, 2 (the deciding pair); phase 2 = pc (and bp) for seeds 0, 1, 2.  Seed 2
#   is optional.  The deciding reading is complete once phase 1 has seeds 0 and 1; phase 2 can be cut if time runs out.
#   0 preflight  1 GPU gates  2 smoke of every arm with resume, PC speed, damage-size check  3 runs  4 summary after each seed
#
# PRE-REGISTERED READING (fixed 2026-12-17 before any result):
#   r_X,s = linear-probe accuracy of arm X's CONTEXT encoder after the run - the damaged context encoder's before it (same
#   code, full 10k test; start probe cached per run).  Seeds used: those finished by pcenc and bpfpc (>= 2, else INCOMPLETE).
#   tol = max(0.01, largest within-arm seed spread of r over pcenc and bpfpc).
#   DAMAGE CHECK (smoke slices): V0's context probe - the damaged one's must be >= 0.03, else stop ("damage 3-4 blocks").
#   EARLY STOP: after seed 0's bpfpc, if r_bpfpc,0 < 0.01 (BP's own credit does not repair 1 point), no PC-credit run is
#   made and the reading is "uninformative: the damage is not repaired by BP's credit in 10 epochs".
#   Informative only if mean r_bpfpc > tol.  DECIDING comparison (same predictor and predictor rule, same damage, same
#   batches; only the credit sent to the encoder differs): Delta_s = r_pcenc,s - r_bpfpc,s
#     mean Delta > tol and every Delta_s > 0  -> "PC's credit repairs the encoder more than BP's"
#     |mean Delta| <= tol                      -> "no difference larger than tol between PC's and BP's repair was detected"
#     mean Delta < -tol and every Delta_s < 0 -> "PC's credit repairs the encoder less than BP's" (+ the fraction of BP's
#                                                repair it achieves, mean r_pcenc / mean r_bpfpc)
#     otherwise                                -> "mixed across seeds"
#   A diverged or collapsed pcenc seed (collapse: context-encoder effective rank < max(2, 0.2 x its start) after step 1000) -> "PC's credit destabilises the encoder during repair".
#   Secondary (same rule, not deciding): pc vs bpfpc (both rules PC), pc vs pcenc (the predictor's own rule), centred kNN.
#   Reported: the raw paired differences per seed; fraction of the damage repaired (end - start) / (V0 - start); feature
#   MSE to V0's context features; encoder and predictor displacement; PC-vs-BP credit alignment at the damaged start and
#   through training; the suite with the intact V0 context encoder.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); J=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$J/sequence.txt"; O=runs_vit/tier4r; mkdir -p $O; FAIL=0
X="--damage-blocks 2 --freeze-target 1 --lr-enc 5e-4"
SEEDS=${SEEDS:-"0 1 2"}; ARMS=${ARMS:-"bpfpc pcenc pc"}
log() { echo "$(date '+%m-%d %H:%M') [tier4r] $*" | tee -a "$L"; }
exec 8>$O/.job.lock; flock -n 8 || { log "another tier4r job is running"; exit 9; }
trap 'rc=$?; tail -1 "$L" 2>/dev/null | grep -q "TIER4R DONE" || log "TIER4R DONE fail=1 (exit rc=$rc before the end)"' EXIT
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
t = open(sys.argv[1]).read(); g = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"^(\w+): GPU vs CPU rel ([-0-9.e+]+) cos ([-0-9.e+]+)", t, re.M)}
b = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"^BP (\w+) vs grad\(loss_fn\): cos ([-0-9.e+]+) ratio ([-0-9.e+]+)", t, re.M)}
need = {"bp_enc", "bp_pred", "pc_enc", "pc_pred", "ref_enc", "ref_pred"}; bad = sorted(need - set(g)) + sorted({"enc", "pred"} - set(b))
bad += [f"BP {k} vs loss_fn {v}" for k, v in b.items() if not (v[0] > 0.9999 and abs(v[1] - 1) < 1e-3)]
bad += [f"{k} rel {v[0]:.1e}" for k, v in g.items() if not k.startswith("pc_") and v[0] >= 1e-4]
bad += [f"{k} sanity rel {v[0]:.1e} cos {v[1]:.4f}" for k, v in g.items() if k.startswith("pc_") and not (v[0] < 0.2 and v[1] > 0.99)]  # recorded deviation: PC only sane
print("joint gate (BP exact, PC sane)", "PASS" if not bad else f"FAIL {bad}", g); sys.exit(0 if not bad else 1)
PYX
  rm -rf $G
  touch $O/gate_joint.ok
fi
for a in $ARMS; do                                # smoke: 6 steps, then resume to 10, on slices
  [ -f $O/smoke_$a/.ok ] && continue
  rm -rf $O/smoke_$a; $PY -W ignore train_joint.py --arm $a --seed 0 $X --max-steps 6 --root "$P" --out $O/smoke_$a > "$J/smoke_$a.log" 2>&1 || { log "smoke $a failed"; exit 5; }
  rm -f $O/smoke_$a/report.json; $PY -W ignore train_joint.py --arm $a --seed 0 $X --max-steps 10 --root "$P" --out $O/smoke_$a >> "$J/smoke_$a.log" 2>&1 || { log "smoke $a (resume) failed"; exit 5; }
  grep -q "RESUME at step 6" "$J/smoke_$a.log" || { log "smoke $a: no resume at step 6"; exit 6; }
  SP=$($PY -c "import json,sys; L={r['step']: r['sec'] for r in json.load(open(sys.argv[1]))['log']}; s=(L[10]-L[7])/3; print(f'{s:.2f} s/step, {s*1950/3600:.1f} h per run')" $O/smoke_$a/train_log.json 2>/dev/null)
  touch $O/smoke_$a/.ok; log "smoke $a ok: speed ${SP:-?}; $(grep RESULT "$J/smoke_$a.log" | tail -1)"
done
DMG=$($PY -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['probe_context_v0']['linear'] - r['probe_context_start']['linear'])" $O/smoke_bpfpc/start_probe.json 2>/dev/null)
log "damage check (smoke slices): V0 - damaged context probe = ${DMG:-?}"
$PY -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 0.03 else 1)" "${DMG:-0}" || { log "DAMAGE TOO SMALL (< 0.03): stop; damage 3-4 blocks instead"; exit 8; }
summarise() {
$PY - $O "$J" >> "$L" 2>&1 <<'PYX'
import json, os, sys
import numpy as np
O, J = sys.argv[1:]; ARMS = ("bpfpc", "pcenc", "pc", "bp"); st, runs = {}, {}
for a in ARMS:
    for s in (0, 1, 2):
        d = f"{O}/{a}_s{s}"
        if os.path.exists(d + "/report.json"):
            r = json.load(open(d + "/report.json")); st[(a, s)] = "done"; c0, c1, cv = r["probe_context_start"], r["probe_context"], r["probe_context_v0"]
            runs[f"{a}_s{s}"] = {"status": "done", "steps": r["steps"], "r_linear": c1["linear"] - c0["linear"], "r_knn_centred": c1["knn_centred"] - c0["knn_centred"],
                                 "frac_repaired_linear": (c1["linear"] - c0["linear"]) / max(cv["linear"] - c0["linear"], 1e-9),
                                 "start_linear": c0["linear"], "end_linear": c1["linear"], "v0_linear": cv["linear"],
                                 "feat_mse_ctx_v0": [r["feat_mse_ctx_v0_start"], r["feat_mse_ctx_v0_end"]], "cka_ctx_v0_end": r["cka_ctx_v0_end"],
                                 "disp_enc_end": r["log"][-1]["disp_enc"], "disp_pred_end": r["log"][-1]["disp_pred"], "align_start": r["align_start"],
                                 "enc_cos_bp_median": float(np.median([x["enc_cos_bp"] for x in r["log"]])),
                                 "eff_rank_ctx": [r["log"][0].get("eff_rank_ctx"), r["log"][-1].get("eff_rank_ctx")]}
        elif os.path.exists(d + "/diverged.json"):
            st[(a, s)] = "diverged"; runs[f"{a}_s{s}"] = {"status": "diverged", **json.load(open(d + "/diverged.json"))}
early = os.path.exists(f"{O}/EARLY_STOP")
def reading(key, X, Y, decides):
    seeds = [s for s in (0, 1, 2) if all(st.get((a, s)) in ("done", "diverged") for a in (X, Y))]; base = {"compare": f"{X} - {Y}", "seeds": seeds, "decides": decides}
    if early: return {**base, "verdict": "uninformative: the damage is not repaired by BP's credit in 10 epochs (pre-registered early stop)"}
    if len(seeds) < 2: return {**base, "verdict": "INCOMPLETE"}
    if any(st[(X, s)] == "diverged" for s in seeds): return {**base, "verdict": f"{X} diverged: PC's credit destabilises the encoder during repair"}
    if any(st[(Y, s)] != "done" for s in seeds): return {**base, "verdict": f"NO READING ({Y} diverged)"}
    d = {a: [runs[f"{a}_s{s}"][key] for s in seeds] for a in (X, Y)}; m = {a: float(np.mean(v)) for a, v in d.items()}
    tol = max([0.01] + [max(v) - min(v) for v in d.values()]); D = [x - y for x, y in zip(d[X], d[Y])]; md = float(np.mean(D))
    res = {**base, "r": d, "mean": m, "tol": tol, "delta_per_seed": D, "mean_delta": md}
    if Y == "bpfpc" and m["bpfpc"] <= tol: return {**res, "verdict": "uninformative: BP's own repair is within tol"}
    if md > tol and all(v > 0 for v in D): v = f"{X} repairs the encoder more than {Y}"
    elif abs(md) <= tol: v = f"no difference larger than tol between {X} and {Y} was detected"
    elif md < -tol and all(v_ < 0 for v_ in D): v = f"{X} repairs the encoder less than {Y} ({m[X] / m[Y]:.0%} of its repair)"
    else: v = "mixed across seeds"
    return {**res, "verdict": v}
R = {}
for k in ("r_linear", "r_knn_centred"):
    for X, Y in (("pcenc", "bpfpc"), ("pc", "bpfpc"), ("pc", "pcenc")):
        R[f"{k}:{X}-{Y}"] = reading(k, X, Y, k == "r_linear" and (X, Y) == ("pcenc", "bpfpc"))
out = {"runs": runs, "early_stop": early, "readings": R}
json.dump(out, open(f"{J}/tier4r_summary.json", "w"), indent=1)
print("TIER4R READING", json.dumps({k: v["verdict"] for k, v in R.items() if k.startswith("r_linear")}))
sys.exit(0 if len(R["r_linear:pcenc-bpfpc"]["seeds"]) >= 2 or early else 1)
PYX
}
rlin() { $PY -c "import json,sys; r=json.load(open('$O/'+sys.argv[1]+'/report.json')); print(r['probe_context']['linear'] - r['probe_context_start']['linear'])" "$1" 2>/dev/null; }
DEC=" bpfpc pcenc "                              # phase 1: the deciding arms for every seed; phase 2: the rest
for ph in 1 2; do for s in $SEEDS; do
  if [ $s = 2 ] && ! { [ -f runs_vit/stageA/bp_d10_lr3e-3_e25_full_s2/predictor.eqx ] && [ -f runs_vit/stageA/epc_alm_blk4_d10_lr3e-3_e25_full_s2_T20g12/predictor.eqx ]; }; then
    log "seed 2 inputs not present: seed 2 skipped (optional)"; break; fi
  for a in $ARMS; do
    case "$DEC" in *" $a "*) [ $ph = 1 ] || continue;; *) [ $ph = 2 ] || continue;; esac
    d=$O/${a}_s$s
    if [ $a != bpfpc ] && [ $a != bp ] && [ $s = 0 ]; then   # pre-registered early stop, before any PC-credit run
      R=$(rlin bpfpc_s0); log "early-stop check: r_bpfpc_s0 = ${R:-?}"
      [ -z "$R" ] && { log "early-stop check could not be made: stopping"; FAIL=1; break 3; }
      if $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) < 0.01 else 1)" "$R"; then
        log "EARLY STOP: BP's credit does not repair 1 point; no PC run (uninformative)"; touch $O/EARLY_STOP; break 3; fi
    fi
    for try in 1 2; do
      [ -f $d/report.json ] && break; [ -f $d/diverged.json ] && { log "skip $a s$s: diverged"; break; }
      $PY -W ignore train_joint.py --arm $a --seed $s $X --root "$P" --out $d >> $d.log 2>&1; rc=$?
      log "train $a s$s try $try rc=$rc $(grep RESULT $d.log | tail -1)"; { [ $rc -eq 0 ] || [ $rc -eq 3 ]; } && break
    done
    [ -f $d/report.json ] || [ -f $d/diverged.json ] || FAIL=1
  done
  summarise; log "summary after phase $ph seed $s written"
done; done
summarise || FAIL=1
log "TIER4R DONE fail=$FAIL"; exit $FAIL
