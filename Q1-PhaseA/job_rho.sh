#!/usr/bin/env bash
# Precision (rho) ablation, LEAN plan (user 2026-12-16), rev 2 after 3 reviewers.  bash job_rho.sh <root> <jobdir>
# Transformer predictor, depth 10, frozen V0 encoder, CIFAR-10.  Readings pre-registered in the wiki before any result.
#   0 GPU gate (waits while another job holds the GPU lock) + smoke of the arms (fatal)
#   1 SCREEN (rho_screen.py, inference only): fixes E3's rho, whether E2 is trained, and how S2 is read (pre-registered rules
#     in rho_screen.py)
#   2 E1 (epc_alm_r1: ePC + multipliers, rho = 1) seed 0, 25 epochs at E7's lr 3e-3 (no lr search: lean plan)
#   3 D1 on E1's clean test nmse v against E7's three seeds (mean m = 0.2123, sample SD s = 0.0130, asserted):
#       SAME   v <= m + s                                       -> S2 seed 0, then E2 seed 0 (if the screen allows)
#       FAIL   stop rule fired, diverged, or v >= 0.30           -> E3 seed 0 (rho from the screen), then S2 seed 0
#       BETWEEN otherwise (pre-registered: "precision improves PC but is not needed for training")  -> as FAIL
#     Follow-up arms: one seed, lr 3e-3 (E7's), the stop rule; "lr not searched" is part of their reading.
#   4 summary -> <jobdir>/rho_ablation_summary.csv and decision_D1.json, screen_decisions.json
# Stop rule (all runs): median per-leaf credit cosine to BP < 0.1 on >= 6 consecutive 200-step log points (spanning >= 1000
# steps) -> the run stops, is evaluated as it stands, records stopped_at.  Each run is retried once after a crash (it resumes);
# a run that still neither finishes nor records divergence stops the job (no decision on incomplete data).
# Exit 0 = branch finished, other = failure (see sequence.txt).
set +e; set -u
mkdir -p "$2" || exit 2; P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; [ -x "$PY" ] || { echo "PY not found: $PY"; exit 3; }
L="$JOBDIR/sequence.txt"; B=runs_vit/stageA; LOCK=$B/.gpu.lock; D=10; T=20; GI=12; LR=3e-3; STOP="--stop-cos 0.1 --stop-window 1000"
log() { echo "$(date '+%m-%d %H:%M') [rho] $*" | tee -a "$L" >&2; }
mkdir -p runs_vit/rho; exec 8>runs_vit/rho/.job.lock; flock -n 8 || { log "another rho job is running"; exit 9; }
FREE=$(df -BG --output=avail . | tail -1 | tr -dc 0-9); [ "$FREE" -ge 20 ] || { log "only ${FREE} GB free"; exit 10; }
gpu() { flock "$LOCK" "$@"; }                    # waits for the GPU lock
log "start at $(git rev-parse --short HEAD) on $(hostname); dirty: $(git status --porcelain -uno | wc -l)"
[ "$($PY -c "import json; d=json.load(open('$B/a0/a0_choice.json')); print(d['T'], d['gn_iters'])")" = "$T $GI" ] || { log "a0_choice is not T=$T gn=$GI"; exit 7; }
for s in 0 1 2; do [ -f $B/epc_alm_blk4_d10_lr3e-3_e25_full_s${s}_T20g12/report.json ] || { log "E7 seed $s report missing"; exit 7; }; done

dir() { echo "$B/$1_d${D}_lr${LR}_e25_full_s$2_T${T}g${GI}"; }   # tag seed
run() {  # tag seed arm [extra] -> 0 done (incl. stopped) | 3 diverged | exits the job after a crash + one retry
  local d; d=$(dir "$1" "$2"); local tag=$1 s=$2 arm=$3; shift 3
  for try in 1 2; do
    [ -f "$d/report.json" ] && return 0
    [ -f "$d/diverged.json" ] && { log "$(basename $d): diverged (recorded)"; return 3; }
    gpu $PY -W ignore train_pred_vit.py --arm $arm --depth $D --lr $LR --epochs 25 --split full --seed $s --T $T --gn-iters $GI $STOP "$@" --out "$d" >> "$d.log" 2>&1
    local rc=$?; log "train $(basename $d) try $try rc=$rc"; grep -q "STOP RULE" "$d.log" && log "  STOPPED by the pre-registered rule"
    [ $rc -eq 3 ] && return 3; [ $rc -eq 0 ] && return 0; sleep 120
  done
  log "$(basename $d) failed twice: stopping (no decision on incomplete data)"; exit 1
}

# 0. gate (job_stageA takes the GPU lock non-blocking: wait while another job holds it) and smoke
until ARCH=vit bash job_stageA.sh "$P" "$JOBDIR" gpugate $D; rc=$?; [ $rc -ne 9 ]; do log "gate: GPU lock busy, waiting"; sleep 300; done
log "gpu gate rc=$rc"; [ $rc -eq 0 ] || exit 4
SM=runs_vit/rho/smoke; rm -rf $SM; mkdir -p $SM
for arm in epc_alm_r1 epc_r1 epc_alm_rfix spc_alm_blk4; do
  x=""; [ $arm = epc_alm_rfix ] && x="--fixed-rho 1000"
  gpu $PY -W ignore train_pred_vit.py --arm $arm --depth $D --lr $LR --split val --seed 0 --T $T --gn-iters $GI --max-steps 3 $STOP $x --out $SM/$arm > "$JOBDIR/smoke_$arm.log" 2>&1 || { log "smoke $arm failed"; exit 5; }
done
$PY - $SM >> "$L" 2>&1 <<'PYX'
import json, math, sys
SM = sys.argv[1]; bad = []; want = {"epc_alm_r1": 1.0, "epc_r1": 1.0, "epc_alm_rfix": 1000.0}
for arm in ("epc_alm_r1", "epc_r1", "epc_alm_rfix", "spc_alm_blk4"):
    l = json.load(open(f"{SM}/{arm}/report.json"))["log"]
    if not all(math.isfinite(x["loss"]) and "leaf_cos" in x for x in l): bad.append((arm, "loss/credit"))
    if arm in want and not all(x["rho"] == want[arm] for x in l): bad.append((arm, "rho", [x["rho"] for x in l]))
    if arm == "spc_alm_blk4" and not all(x.get("rho_mode") == "per-block" and x["rho_used_min"] >= 1.0 for x in l): bad.append((arm, "per-block rho"))
    print(f"SMOKE {arm}: rho {[x['rho'] for x in l]} cos_bp {[round(x['cos_bp'], 3) for x in l]} sec {l[-1]['sec']}")
print("SMOKE", "PASS" if not bad else f"FAIL {bad}"); sys.exit(1 if bad else 0)
PYX
rc=$?; log "smoke checks rc=$rc"; [ $rc -eq 0 ] || exit 5

# 1. screen
SCR=runs_vit/rho/screen_d10.json
[ -f $SCR ] || { gpu $PY -W ignore rho_screen.py "$P" $SCR > "$JOBDIR/screen.log" 2>&1; log "screen rc=$?"; }
[ -f $SCR ] || { log "screen failed: stopping"; exit 1; }
cp $SCR "$JOBDIR/screen_decisions.json"
read E3RHO E2OK S2READ < <($PY -c "import json; d=json.load(open('$SCR'))['decisions']; print(d['E3_rho'], int(d['E2_train']), d['S2_reading'].split()[0])")
log "screen: E3 rho $E3RHO, E2 trained $E2OK, S2 read as $S2READ"

# 2. E1 seed 0
run epc_alm_r1 0 epc_alm_r1

# 3. decision D1 (pre-registered)
DEC=$($PY - "$B" "$(dir epc_alm_r1 0)" "$JOBDIR" <<'PYX' | tee -a "$L" | tail -1
import json, math, os, statistics as S, sys
B, d, J = sys.argv[1:]
e7 = [json.load(open(f"{B}/epc_alm_blk4_d10_lr3e-3_e25_full_s{s}_T20g12/report.json"))["eval"]["clean"]["nmse"] for s in (0, 1, 2)]
m, s = S.mean(e7), S.stdev(e7); assert abs(m - 0.2123) < 1e-4 and abs(s - 0.0130) < 1e-4, (m, s)   # the pre-registered values
# Correction 2026-12-19 (user OK): the pre-registration wrote s = 0.0130 but the true SD is 0.012926 (rounds to 0.0129); the
# old 5e-5 check failed on that rounding and the job exited before D1.  The thresholds use the computed m and s, as before;
# E1's clean nmse (0.678) is far past the fail line (0.30) whichever rounding is used.
out = {"E7": e7, "E7_mean": m, "E7_sd": s, "same_max": m + s, "fail_min": 0.30}
if os.path.exists(d + "/diverged.json"):
    out.update(E1=None, decision="FAIL", why="diverged")
else:
    r = json.load(open(d + "/report.json")); v = r["eval"]["clean"]["nmse"]; st = r.get("stopped_at", 0)
    out.update(E1=v, stopped_at=st)
    out["decision"] = "FAIL" if (st or not math.isfinite(v) or v >= 0.30) else "SAME" if v <= m + s else "BETWEEN"
json.dump(out, open(os.path.join(J, "decision_D1.json"), "w"), indent=1)
print(f"   D1: E1 = {out['E1']} vs E7 {m:.4f} +- {s:.4f} (same <= {m + s:.4f}, fail >= 0.30) -> {out['decision']}"); print(out["decision"])
PYX
)
log "D1 decision: ${DEC:-none}"
case "$DEC" in
  SAME)         run spc_alm_blk4 0 spc_alm_blk4
                if [ "$E2OK" = 1 ]; then run epc_r1 0 epc_r1; else log "E2 not trained (screen: E2 credit at init < 0.3)"; fi ;;
  FAIL|BETWEEN) run "epc_alm_rfix${E3RHO%.*}" 0 epc_alm_rfix --fixed-rho $E3RHO
                run spc_alm_blk4 0 spc_alm_blk4 ;;
  *)            log "D1 could not be made"; exit 1 ;;
esac

# 4. summary of every cell (and the reference cells)
$PY - "$B" "$JOBDIR/rho_ablation_summary.csv" <<'PYX' >> "$L" 2>&1
import csv, glob, json, os, statistics as S, sys
B, out = sys.argv[1:]; rows = []
cell = {"epc_alm_r1": "E1", "epc_r1": "E2", "spc_alm_blk4": "S2", "epc_alm_blk4": "E7", "epc_alm_k4": "E4", "epc_k4": "E5", "epc_k16": "E6", "spc_u1": "S1", "bp": "BP"}
for d in sorted(glob.glob(f"{B}/*_d10_lr*_e25_full_s*")):
    n = os.path.basename(d); arm = n.split("_d10_")[0]; c = "E3" if arm.startswith("epc_alm_rfix") else cell.get(arm)
    if c is None or not os.path.isdir(d): continue
    dv = os.path.exists(d + "/diverged.json"); f = d + "/report.json"
    if not os.path.exists(f) and not dv: continue
    r = json.load(open(f)) if os.path.exists(f) else json.load(open(d + "/train_log.json"))
    lg = r.get("log", []); lc = [S.median(x["leaf_cos"]) for x in lg if "leaf_cos" in x]
    rows.append({"cell": c, "run": n, "nmse": r["eval"]["clean"]["nmse"] if "eval" in r else "", "diverged": int(dv), "stopped_at": r.get("stopped_at", 0),
                 "median_leafcos_med": round(S.median(lc), 4) if lc else "", "median_leafcos_min": round(min(lc), 4) if lc else "",
                 "peak_gain_med": max((x.get("gain_med", 0) for x in lg), default=""), "commit": r.get("commit", "")})
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"summary: {len(rows)} runs -> {out}")
PYX
rc=$?; [ $rc -eq 0 ] && [ -s "$JOBDIR/rho_ablation_summary.csv" ] || { log "summary FAILED"; exit 1; }
log "done ($DEC branch)"
