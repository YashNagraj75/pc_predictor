#!/usr/bin/env bash
# Tier 4 (2026-12-16): joint encoder fine-tune from V0 + each rule's own stage-A predictor, 10 epochs, PC and BP x seeds 0-1.
#   bash job_tier4.sh <root> <jobdir>       (A6000; resumable: finished / diverged runs are skipped)
#   1 GPU-vs-CPU gradient gate (fatal)   2 smoke: 10 steps of each rule incl. the end evaluation (fatal)   3 V0 baseline
#   4 runs in the order pc s0, bp s0, pc s1, bp s1   5 summary and the pre-registered reading -> <jobdir>/tier4_summary.json
# Pre-registered reading (fixed before any result): d = target-encoder linear-probe accuracy after - V0 (same code, full
# 10k test); per rule the mean over seeds; tol = max(0.01, largest seed-to-seed difference of d within a rule).
#   PC >= BP - tol: "PC's credit trains the encoder as well as BP's";  PC < BP - tol and PC d >= 0: "PC trains the encoder,
#   less than BP";  PC < BP - tol and PC d < 0: "PC's credit degrades the encoder".  Same rule on centred kNN, reported;
#   the linear probe decides.  A collapsed or diverged run is reported as such and counts as d = -inf for its rule.
set +e; set -u
P=$(readlink -f "$1"); J=$(readlink -f "$2"); mkdir -p "$J"; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; L="$J/sequence.txt"; O=runs_vit/tier4; mkdir -p $O; FAIL=0
log() { echo "$(date '+%m-%d %H:%M') [tier4] $*" | tee -a "$L"; }
exec 8>$O/.job.lock; flock -n 8 || { log "another tier4 job is running"; exit 9; }
log "start at $(git rev-parse --short HEAD) on $(hostname); $(nvidia-smi --query-gpu=name --format=csv,noheader)"
ARCH=vit bash job_stageA.sh "$P" "$J" gpugate 10; rc=$?; log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4
for r in bp pc; do
  [ -f $O/smoke_$r/report.json ] && continue
  rm -rf $O/smoke_$r; $PY -W ignore train_joint.py --rule $r --seed 0 --max-steps 10 --root "$P" --out $O/smoke_$r > "$J/smoke_$r.log" 2>&1 || { log "smoke $r failed"; exit 5; }
  log "smoke $r: $(grep RESULT "$J/smoke_$r.log" | tail -1) $(grep -o '"sec": [0-9]*' "$J/smoke_$r.log" | tail -1)"
done
[ -f $O/baseline/baseline.json ] || { $PY -W ignore train_joint.py --baseline --root "$P" --out $O/baseline > "$J/baseline.log" 2>&1; log "baseline rc=$?"; }
for s in 0 1; do for r in pc bp; do
  d=$O/${r}_s$s
  [ -f $d/report.json ] && continue; [ -f $d/diverged.json ] && { log "skip $r s$s: diverged earlier"; continue; }
  $PY -W ignore train_joint.py --rule $r --seed $s --root "$P" --out $d >> $d.log 2>&1; rc=$?; log "train $r s$s rc=$rc $(grep RESULT $d.log | tail -1)"
  case $rc in 0|3) ;; *) FAIL=1;; esac
done; done
$PY - $O "$J" >> "$L" 2>&1 <<'PYX'
import json, math, os, sys
O, J = sys.argv[1:]; b = json.load(open(f"{O}/baseline/baseline.json"))["gate_v0"]["trained"]; out = {"v0": b, "runs": {}, "reading": {}}
for r in ("pc", "bp"):
    for s in (0, 1):
        d = f"{O}/{r}_s{s}"
        if os.path.exists(d + "/report.json"):
            g = json.load(open(d + "/report.json")); t = g["gate"]["trained"]
            out["runs"][f"{r}_s{s}"] = {"d_linear": t["linear"] - b["linear"], "d_knn_centred": t["knn_centred"] - b["knn_centred"], "eff_rank": t["eff_rank"],
                                        "clean_nmse": g["suite"]["clean"]["nmse"], "clean_nmse_v0_targets": g["suite_v0_targets"]["clean"]["nmse"]}
        else:
            out["runs"][f"{r}_s{s}"] = {"d_linear": -math.inf, "d_knn_centred": -math.inf, "status": "diverged" if os.path.exists(d + "/diverged.json") else "missing"}
for key in ("d_linear", "d_knn_centred"):
    v = {r: [out["runs"][f"{r}_s{s}"][key] for s in (0, 1)] for r in ("pc", "bp")}
    fin = [abs(x[0] - x[1]) for x in v.values() if all(math.isfinite(y) for y in x)]
    tol = max([0.01] + fin); m = {r: sum(x) / 2 for r, x in v.items()}
    verdict = ("PC's credit trains the encoder as well as BP's" if m["pc"] >= m["bp"] - tol else
               "PC trains the encoder, less than BP" if m["pc"] >= 0 else "PC's credit degrades the encoder")
    out["reading"][key] = {"mean": m, "tol": tol, "verdict": verdict, "decides": key == "d_linear"}
json.dump(out, open(f"{J}/tier4_summary.json", "w"), indent=1, default=str); print("TIER4 READING", json.dumps(out["reading"], default=str))
missing = [k for k, v in out["runs"].items() if v.get("status") == "missing"]; sys.exit(1 if missing else 0)
PYX
[ $? -eq 0 ] || FAIL=1
log "TIER4 DONE fail=$FAIL"; exit $FAIL
