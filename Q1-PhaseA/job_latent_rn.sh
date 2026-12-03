#!/usr/bin/env bash
# ResNet latent analysis + gradient locality for both architectures (plan_resnet_predictor.md).  GPU gates at 20 and 12 blocks,
# known-answer tests, latent_vit.py (ARCH=resnet) -> runs_vit/latent_rn, output checks, then gradloc.py on every transformer and
# ResNet model.  bash job_latent_rn.sh <root> <jobdir>.  Resumable; exit 0 only if everything passed.
set +e; set -u
P="$1"; JOBDIR=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; [ -x "$PY" ] || { echo "PY not found: $PY"; exit 3; }; L="$JOBDIR/sequence.txt"; LOCK=runs_vit/stageA/.gpu.lock; OUT=runs_vit/latent_rn
log() { echo "$(date '+%m-%d %H:%M') [latent_rn] $*" >> "$L"; }
for D in 20 12; do ARCH=resnet bash job_stageA.sh "$P" "$JOBDIR" gpugate $D; rc=$?; log "gpu gate resnet d$D rc=$rc"; [ $rc -eq 0 ] || exit 4; done
flock -n $LOCK $PY -W ignore test_latent_vit.py > "$JOBDIR/test_latent.log" 2>&1; rc=$?; log "test_latent_vit rc=$rc"; [ $rc -eq 0 ] || exit 5
flock -n $LOCK $PY -W ignore test_gradloc.py "$P" > "$JOBDIR/test_gradloc.log" 2>&1; rc=$?; log "test_gradloc rc=$rc"; [ $rc -eq 0 ] || exit 5
mkdir -p $OUT
ARCH=resnet flock -n $LOCK $PY -W ignore latent_vit.py "$P" $OUT 20 12 > "$JOBDIR/latent_rn.log" 2>&1; rc=$?; log "latent_vit resnet rc=$rc"; [ $rc -eq 0 ] || exit 6
$PY - $OUT >> "$L" 2>&1 <<'PYX'
import glob, json, sys
out = sys.argv[1]; bad = []
R = [json.load(open(f)) for f in sorted(glob.glob(out + "/latent_*.json"))]
for r in R:
    if r.get("arch") != "resnet": bad.append((r["run"], "arch", r.get("arch")))
    if r["arm"] != "init" and not r.get("reproduces_report"): bad.append((r["run"], "report", r.get("report_dev")))
    if not (max(r["instr_vs_model_rel"].values()) <= 1e-3): bad.append((r["run"], "instr", r["instr_vs_model_rel"]))
    for c, v in r["conds"].items():
        if not (abs(v["band_sum_check"] - 1) <= 1e-5 and abs(v["dist_sum_check"] - 1) <= 1e-5): bad.append((r["run"], c, "sum checks"))
    if not (r["conds"]["noise"]["noise"]["split_check_rel"] <= 1e-3): bad.append((r["run"], "noise split"))
want_counts = {20: {"bp": 5, "init": 1, "epc_alm_blk4": 3, "spc_u1": 1}, 12: {"bp": 5, "init": 1, "epc_alm_blk4": 1, "spc_u1": 1}}
for d, want in want_counts.items():
    man = json.load(open(f"{out}/runs_d{d}.json")); names = {nm for nm, _, _ in man["runs"]}
    have = {r["run"] for r in R if r["depth"] == d}
    if names != have: bad.append((d, "runs vs results", sorted(names - have), sorted(have - names)))
    ar = [a for _, a, _ in man["runs"] if a != "bp_lrmatch"]   # lr-matched BP controls appear only if a PC arm used another lr
    for a, k in want.items():
        if ar.count(a) != k: bad.append((d, a, "count", ar.count(a), "expected", k))
    if len(ar) != sum(want.values()): bad.append((d, "unexpected arms", ar))
    m = len(names); ck = json.load(open(f"{out}/cka_d{d}.json"))["pairs"]
    if len(ck) != m * (m - 1) // 2: bad.append((d, "cka pairs", len(ck), m * (m - 1) // 2))
print("OUTPUT CHECKS", "PASS" if not bad else f"FAIL {bad}")
sys.exit(1 if bad else 0)
PYX
rc=$?; log "output checks rc=$rc"; [ $rc -eq 0 ] || exit 7
flock -n $LOCK $PY -W ignore gradloc.py "$P" runs_vit/gradloc.json runs_vit/latent:vit:10,6 $OUT:resnet:20,12 > "$JOBDIR/gradloc.log" 2>&1; rc=$?
log "gradloc rc=$rc"; exit $rc
