#!/usr/bin/env bash
# Follow-up runs, round 2 (user OK 2026-12-22).  Readings: extra2_prereg.md.   bash job_extra2.sh <root> <jobdir>
#   0 GPU gate + 3-step smoke of the rho = 100 arm (fatal)
#   B lag_followup.py on the ablation arms, A dial_sweep.py   (inference; a failure is logged and does not stop C)
#   C epc_alm_rfix at rho = 100, seed 0, 25 epochs (one retry after a crash; it resumes), then lag_followup.py on it
#   summary -> <jobdir>/extra2_summary.json.   Exit 0 only if every part finished.
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; [ -x "$PY" ] || { echo "PY not found: $PY"; exit 3; }
L="$JOBDIR/sequence.txt"; B=runs_vit/stageA; LOCK=$B/.gpu.lock; F=runs_vit/followup2; fail=0
log() { echo "$(date '+%m-%d %H:%M') [extra2] $*" | tee -a "$L" >&2; }
mkdir -p $F; exec 8>$F/.job.lock; flock -n 8 || { log "another extra2 job is running"; exit 9; }
FREE=$(df -BG --output=avail . | tail -1 | tr -dc 0-9); [ "$FREE" -ge 20 ] || { log "only ${FREE} GB free"; exit 10; }
gpu() { flock "$LOCK" "$@"; }
log "start at $(git rev-parse --short HEAD) on $(hostname); md5 $(cat extra2_prereg.md dial_sweep.py lag_followup.py job_extra2.sh | md5sum | cut -c1-8)"
until ARCH=vit bash job_stageA.sh "$P" "$JOBDIR" gpugate 10; rc=$?; [ $rc -ne 9 ]; do log "gate: GPU lock busy, waiting"; sleep 300; done
log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4
ARM="--arm epc_alm_rfix --fixed-rho 100 --depth 10 --lr 3e-3 --seed 0 --T 20 --gn-iters 12 --stop-cos 0.1 --stop-window 1000"
rm -rf $F/smoke; gpu $PY -W ignore train_pred_vit.py $ARM --split val --max-steps 3 --out $F/smoke > "$JOBDIR/smoke.log" 2>&1
$PY -c "
import json, math; l = json.load(open('$F/smoke/report.json'))['log']
assert l and all(math.isfinite(x['loss']) and x['rho'] == 100.0 and 'leaf_cos' in x for x in l), l; print('SMOKE ok', [round(x['cos_bp'], 4) for x in l], 'sec', l[-1]['sec'])" >> "$L" 2>&1 || { log "smoke FAILED"; exit 5; }
s0=_d10_lr3e-3_e25_full_s0_T20g12
if [ ! -f $F/lag/lag_ablation.json ]; then
  gpu $PY -W ignore lag_followup.py "$P" $F/lag epc_alm_rfix1000$s0 epc_alm_r1$s0 spc_alm_blk4$s0 epc_alm_k4$s0 epc_k4_d10_lr1e-3_e25_full_s0_T20g12 epc_k16$s0 > "$JOBDIR/lag.log" 2>&1
  rc=$?; log "B lag rc=$rc"; [ $rc -eq 0 ] || fail=1; grep -E "^(LAG|READING|CHECK)" "$JOBDIR/lag.log" >> "$L"
fi
if [ ! -f $F/dial.json ]; then
  gpu $PY -W ignore dial_sweep.py "$P" $F/dial.json >> "$JOBDIR/dial.log" 2>&1; rc=$?; log "A dial rc=$rc"; [ $rc -eq 0 ] || fail=1
fi
d=$B/epc_alm_rfix100$s0
for try in 1 2; do
  [ -f $d/report.json ] || [ -f $d/diverged.json ] && break
  gpu $PY -W ignore train_pred_vit.py $ARM --epochs 25 --split full --out $d >> $d.log 2>&1; rc=$?; log "C train try $try rc=$rc"
  grep -q "STOP RULE" $d.log && log "  STOPPED by the pre-registered rule"; [ $rc -eq 0 ] || [ $rc -eq 3 ] || sleep 120
done
if [ -f $d/report.json ]; then
  gpu $PY -W ignore lag_followup.py "$P" $F/lag epc_alm_rfix100$s0 > "$JOBDIR/lag100.log" 2>&1; rc=$?; log "lag rho100 rc=$rc"; [ $rc -eq 0 ] || fail=1
  grep "^LAG epc_alm_rfix100" "$JOBDIR/lag100.log" >> "$L"
elif [ ! -f $d/diverged.json ]; then log "C did not finish"; fail=1; fi
$PY - "$d" $F "$JOBDIR/extra2_summary.json" >> "$L" 2>&1 <<'PYX'
import json, math, os, sys
d, F, out = sys.argv[1:]; S = {}
for k, f in (("dial", F + "/dial.json"), ("lag", F + "/lag/lag_ablation.json"), ("lag_rho100", F + "/lag/lag_rho100.json")):
    if os.path.exists(f):
        r = json.load(open(f)); S[k] = r["readings"] if k == "dial" else {"reading": r.get("reading_rho1000"), "steps": {n: m["stream"]["median_step"] for n, m in r["models"].items()}, "verdicts": {n: m["verdict"] for n, m in r["models"].items()}}
def reading_C(log, v, bad):                      # extra2_prereg.md, part C
    g = [x for x in log if x["step"] % 200 == 0 and x["step"] >= 200 and "gain_med" in x]
    col = next((x["step"] for x in g if x["gain_med"] < 1 or (x["step"] > 400 and x["loss"] > 0.35)), math.inf)
    run = 0; grew = False; start = None
    for x in g:
        if x["gain_med"] > 1000:
            start = x["step"] if run == 0 else start; run += 1; grew = grew or (run >= 3 and start < col)
        else: run = 0
    s = sum(x["gain_med"] > 400 for x in g) / max(1, len(g)); f = bad or not math.isfinite(v) or v >= 0.25
    t = ("a fixed precision failed after the gain outgrew it" if grew else "training failed, not explained by the gain outgrowing the precision") if f else \
        "partly degraded; inconclusive" if v > 0.2253 else \
        "training succeeded with the precision below a quarter of the gain for much of the run: keeping up is not needed" if s >= 0.30 else "uninformative about tracking: the gain stayed near the fixed precision"
    return {"nmse": v, "share_gain_gt_400": s, "first_collapse_log": None if col == math.inf else col, "gain_gt_1000_3_logs": grew, "peak_gain_med": max((x["gain_med"] for x in g), default=None),
            "median_cos_bp": sorted(x["cos_bp"] for x in g)[len(g) // 2] if g else None, "reading": t}
dv = os.path.exists(d + "/diverged.json")
if dv or os.path.exists(d + "/report.json"):
    r = json.load(open(d + ("/train_log.json" if dv else "/report.json"))); S["rho100"] = {**reading_C(r["log"], math.inf if dv else r["eval"]["clean"]["nmse"], dv or bool(r.get("stopped_at", 0))), "diverged": dv, "stopped_at": r.get("stopped_at", 0)}
json.dump(S, open(out, "w"), indent=1); print("SUMMARY", json.dumps({k: (v.get("reading") if k != "dial" else {q: (v[q].get("reading") if isinstance(v.get(q), dict) else None) for q in v}) for k, v in S.items()}, indent=1))
PYX
[ $? -eq 0 ] || fail=1; log "done fail=$fail"; exit $fail
