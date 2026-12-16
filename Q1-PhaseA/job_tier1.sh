#!/usr/bin/env bash
# Tier-1 controls (2026-12-16; wiki: Method - Tier-1 controls, pre-registered readings P0-P6).  bash job_tier1.sh <root> <jobdir>
#   1 GPU gates + smoke (fatal)   2 inference on the existing models: pcdev, credit, states, disp, noise (non-fatal)
#   3 training per architecture: BP seeds 0-2 re-run with trajectory checkpoints (reproduction gate), annealed short-schedule
#     BP ladder (4 lengths x 3 seeds; a shorter 5th length if the shortest does not bracket PC's clean error), bp_gn99 (1 seed),
#     bp_ou (3 seeds, Adam-metric profile from pcdev, only if pcdev's gate P0(c) passed), bp_ou with tau_sys = 5 epochs
#     (1 seed, sensitivity), BP lr 1e-2 (5-epoch validation only)   4 analyses on all models, then the report   5 output checks.
# rev 3 (2nd review round): verdict code in tier1_verdicts.py, unit-tested here before anything runs.
# Resumable: finished runs/analyses are skipped, diverged runs are recorded and skipped.  Exit 0 only if everything passed.
set +e; set -u
P=$(readlink -f "$1"); JOBDIR=$(readlink -f "$2"); mkdir -p "$JOBDIR"; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; [ -x "$PY" ] || { echo "PY not found: $PY"; exit 3; }
L="$JOBDIR/sequence.txt"; LOCK=runs_vit/stageA/.gpu.lock; FAIL=0
log() { echo "$(date '+%m-%d %H:%M') [tier1] $*" | tee -a "$L"; }
mkdir -p runs_vit/tier1 runs_vit/tier1_rn
exec 8>runs_vit/tier1/.job.lock; flock -n 8 || { log "another tier1 job is running"; exit 9; }
FREE=$(df -BG --output=avail . | tail -1 | tr -dc 0-9); [ "$FREE" -ge 40 ] || { log "only ${FREE} GB free"; exit 10; }
gpu() { flock -n -E 73 "$LOCK" "$@"; local rc=$?; [ $rc -eq 73 ] && { log "GPU lock held by another job: stopping (relaunch later)"; exit 73; }; return $rc; }
cpu() { JAX_PLATFORMS=cpu XLA_FLAGS= "$@"; }
log "start at $(git rev-parse --short HEAD) on $(hostname); $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader 2>/dev/null); free $(free -g | awk '/Mem/{print $7}') GB RAM"
$PY test_tier1_verdicts.py >> "$L" 2>&1 || { log "verdict unit tests FAILED"; exit 6; }
declare -A DEP=([vit]=10 [resnet]=20) SUF=([vit]= [resnet]=_rn) LAD=([vit]="195 390 585 975" [resnet]="200 400 800 1600")
an() {  # mode arch [cpu] -> non-fatal analysis step
  local M=$1 A_=$2 O=runs_vit/tier1/analysis_$2; local run=gpu; [ "${3:-}" = cpu ] && run=cpu
  $run $PY -W ignore tier1_analysis.py "$P" $M $A_ ${DEP[$A_]} $O >> "$JOBDIR/${M}_${A_}.log" 2>&1; local rc=$?
  log "analysis $M $A_ rc=$rc"; [ $rc -eq 0 ] || FAIL=1; return $rc
}
train() {  # arch dir args... -> 0 done | 3 diverged (recorded) | other: failure (recorded, job continues)
  local A_=$1 d=$2; shift 2
  [ -f "$d/report.json" ] && return 0
  [ -f "$d/diverged.json" ] && { log "skip $(basename $d): diverged earlier"; return 3; }
  gpu $PY -W ignore train_pred_vit.py --arch $A_ --out "$d" "$@" >> "$d.log" 2>&1; local rc=$?
  log "train $(basename $d) rc=$rc"
  case $rc in 0) ;; 3) log "  $(basename $d) DIVERGED (result recorded)";; *) FAIL=1;; esac
  return $rc
}

# 1. GPU-vs-CPU gates (fatal)
for A_ in vit resnet; do ARCH=$A_ bash job_stageA.sh "$P" "$JOBDIR" gpugate ${DEP[$A_]}; rc=$?; log "gpu gate $A_ rc=$rc"; [ $rc -eq 0 ] || exit 4; done

# 2. smoke (fatal): bp_gn99 on both architectures (cosine 0.99, pos fixed, loss differs from same-seed BP), epoch/trajectory
#    checkpoints written and loadable
SM=runs_vit/tier1/smoke; rm -rf $SM; mkdir -p $SM
for A_ in vit resnet; do
  for arm in bp bp_gn99; do
    gpu $PY -W ignore train_pred_vit.py --arch $A_ --arm $arm --depth ${DEP[$A_]} --lr 3e-3 --split val --seed 0 --max-steps 3 --log-gain 1 --out $SM/${arm}_$A_ > "$JOBDIR/smoke_${arm}_$A_.log" 2>&1 || { log "smoke $arm $A_ failed"; exit 5; }
  done
done
gpu $PY -W ignore train_pred_vit.py --arm bp --depth 10 --lr 3e-3 --split val --seed 0 --max-steps 176 --epoch-ckpts 1 --early-every 25 --out $SM/ckpts > "$JOBDIR/smoke_ckpts.log" 2>&1 || { log "smoke ckpts failed"; exit 5; }
cpu $PY - "$P" $SM >> "$L" 2>&1 <<'PYX'
import json, os, sys
sys.path.insert(0, os.getcwd()); import numpy as np, jax, equinox as eqx, train_pred_vit as A
P, SM = sys.argv[1:]; vc = A.load_encoders(os.path.join(P, "Q1-PhaseA/runs_vit/v0_d6_s0"))[0]; bad = []
for arch, d in (("vit", 10), ("resnet", 20)):
    lg = json.load(open(f"{SM}/bp_gn99_{arch}/train_log.json"))["log"]; lb = json.load(open(f"{SM}/bp_{arch}/train_log.json"))["log"]
    if not all(abs(r["noise_cos"] - 0.99) <= 0.005 and np.isfinite(r["adam_cos"]) and (r["step"] == 1 or 0 < r["adam_cos"] <= 1) for r in lg): bad.append((arch, "noise_cos/adam_cos", [(r["noise_cos"], r["adam_cos"]) for r in lg]))
    if not all(r.get("gain_med", 0) > 0 for r in lb): bad.append((arch, "BP gain not logged"))
    if lg[-1]["loss"] == lb[-1]["loss"]: bad.append((arch, "noise had no effect on the loss"))
    a = A.ACfg(arm="bp_gn99", depth=d, arch=arch); p0 = A.make_predictor(vc, a)
    pr = eqx.tree_deserialise_leaves(f"{SM}/bp_gn99_{arch}/predictor.eqx", p0)
    if not np.array_equal(np.asarray(pr.pos), np.asarray(p0.pos)): bad.append((arch, "positional table moved"))
a = A.ACfg(arm="bp", depth=10); p0 = A.make_predictor(vc, a)
fs = ["ep01"] + [f"step{t:04d}" for t in range(25, 176, 25)]
for f in fs:
    try: eqx.tree_deserialise_leaves(f"{SM}/ckpts/epochs/{f}.eqx", p0)
    except Exception as e: bad.append(("ckpt", f, str(e)[:80]))
print("SMOKE", "PASS" if not bad else f"FAIL {bad}"); sys.exit(1 if bad else 0)
PYX
rc=$?; log "smoke checks rc=$rc"; [ $rc -eq 0 ] || exit 5

# 3. inference on the existing models (non-fatal; bp_ou depends on pcdev).  pcdev runs once: its profile must not change
#    under runs that use it (review N3/N6); the candidate profile records the gate even when it fails.
for A_ in vit resnet; do
  O=runs_vit/tier1/analysis_$A_; [ -f $O/pert_d${DEP[$A_]}.candidate.json ] || an pcdev $A_
  an credit $A_ cpu; an states $A_; an disp $A_
done

# bp_ou smoke (3 steps per architecture, needs pcdev's profile): trainer exit code, finite cosines, profile groups = model groups
for A_ in vit resnet; do
  PF=runs_vit/tier1/analysis_$A_/pert_d${DEP[$A_]}.json; [ -f $PF ] || { log "no bp_ou profile for $A_ (pcdev failed or its gate P0(c) failed)"; continue; }
  [ -f $PF.smoke_failed ] && continue
  gpu $PY -W ignore train_pred_vit.py --arch $A_ --arm bp_ou --depth ${DEP[$A_]} --lr 3e-3 --split val --seed 0 --max-steps 3 --pert-file $(readlink -f $PF) --out $SM/bp_ou_$A_ > "$JOBDIR/smoke_bp_ou_$A_.log" 2>&1 \
  && cpu $PY -c "import json,math,sys; l=json.load(open('$SM/bp_ou_$A_/train_log.json'))['log']; print('SMOKE bp_ou $A_', [(r['noise_cos'], r['adam_cos']) for r in l]); sys.exit(0 if all(0 < r['noise_cos'] <= 1 and math.isfinite(r['adam_cos']) and (r['step'] == 1 or 0 < r['adam_cos'] <= 1) for r in l) else 1)" >> "$L" 2>&1
  [ $? -eq 0 ] || { log "bp_ou smoke failed for $A_: bp_ou skipped"; touch $PF.smoke_failed; FAIL=1; }
done

# 4. training
for A_ in vit resnet; do
  D=${DEP[$A_]}; B=runs_vit/tier1${SUF[$A_]}; PF=runs_vit/tier1/analysis_$A_/pert_d$D.json
  for s in 0 1 2; do
    train $A_ $B/bp_d${D}_lr3e-3_e25_full_s${s}_ep --arm bp --depth $D --lr 3e-3 --epochs 25 --split full --seed $s --epoch-ckpts 1 --early-every 25 --log-gain 1
    if [ -f $B/bp_d${D}_lr3e-3_e25_full_s${s}_ep/report.json ]; then   # P0(a): must reproduce the stage-A run (1e-4); the report excludes a failing path
      cpu $PY - $B/bp_d${D}_lr3e-3_e25_full_s${s}_ep runs_vit/stageA${SUF[$A_]}/bp_d${D}_lr3e-3_e25_full_s${s} >> "$L" 2>&1 <<'PYX'
import json, sys
a, b = (json.load(open(x + "/report.json"))["eval"] for x in sys.argv[1:3])
dev = max(abs(a[c]["nmse"] - b[c]["nmse"]) / b[c]["nmse"] for c in ("clean", "ctx_drop25", "ctx_drop50", "square", "noise"))
print("REPRO", sys.argv[1].split("/")[-1], f"max rel dev {dev:.2e}", "PASS" if dev <= 1e-4 else "FAIL"); sys.exit(0 if dev <= 1e-4 else 1)
PYX
      [ $? -eq 0 ] || FAIL=1
    fi
  done
  LADN="${LAD[$A_]}"
  for N in $LADN; do for s in 0 1 2; do
    train $A_ $B/bp_d${D}_lr3e-3_sched${N}_s${s} --arm bp --depth $D --lr 3e-3 --sched-steps $N --split full --seed $s
  done; done
  # P0(e) bracketing (pre-registered): if the shortest length's seed-mean clean error is not above every PC seed's, add N/2
  N0=${LADN%% *}; EXTRA=$(cpu $PY -c "import glob,json,numpy as np
l=[json.load(open(f))['eval']['clean']['nmse'] for f in glob.glob('$B/bp_d${D}_lr3e-3_sched${N0}_s*/report.json')]
p=[json.load(open(f))['eval']['clean']['nmse'] for f in glob.glob('runs_vit/stageA${SUF[$A_]}/epc_alm_blk4_d${D}_lr*_e25_full_s*_*/report.json')]
print($N0 // 2 if l and p and np.mean(l) <= max(p) else 0)")
  log "ladder bracketing $A_: extra length ${EXTRA:-?}"
  if [ "${EXTRA:-0}" != 0 ]; then for s in 0 1 2; do
    train $A_ $B/bp_d${D}_lr3e-3_sched${EXTRA}_s${s} --arm bp --depth $D --lr 3e-3 --sched-steps $EXTRA --split full --seed $s; done; fi
  train $A_ $B/bp_gn99_d${D}_lr3e-3_e25_full_s0 --arm bp_gn99 --depth $D --lr 3e-3 --epochs 25 --split full --seed 0 --log-gain 1
  if [ -f $PF ] && [ ! -f $PF.smoke_failed ]; then
    for s in 0 1 2; do train $A_ $B/bp_ou_d${D}_lr3e-3_e25_full_s${s} --arm bp_ou --depth $D --lr 3e-3 --epochs 25 --split full --seed $s --pert-file $(readlink -f $PF) --log-gain 1; done
    [ -f ${PF%.json}.tau5.json ] || cpu $PY -c "import json; p=json.load(open('$PF')); p['tau_sys_steps'] *= 5; json.dump(p, open('${PF%.json}.tau5.json', 'w'), indent=1)"
    train $A_ $B/bp_ou-tau5_d${D}_lr3e-3_e25_full_s0 --arm bp_ou --depth $D --lr 3e-3 --epochs 25 --split full --seed 0 --pert-file $(readlink -f ${PF%.json}.tau5.json) --log-gain 1
  else log "bp_ou not run for $A_ (no passing profile or failed smoke)"; FAIL=1; fi
  train $A_ $B/bp_d${D}_lr1e-2_e5_val_s0 --arm bp --depth $D --lr 1e-2 --epochs 5 --split val --seed 0    # P5 (no 25-epoch follow-up, review R19)
done

# 5. analyses on all models, then the pre-registered report
for A_ in vit resnet; do an states $A_; an cka $A_ cpu; an disp $A_; an noise $A_; an latent $A_; an report $A_ cpu; done

# 6. output checks: every expected run finished or recorded as diverged; every reading present (review N2/N5)
for A_ in vit resnet; do
  cpu $PY - "$P" $A_ ${DEP[$A_]} >> "$L" 2>&1 <<'PYX'
import glob, json, os, sys
P, arch, D = sys.argv[1], sys.argv[2], int(sys.argv[3]); sys.argv = ["x", P, "report", arch, str(D), f"runs_vit/tier1/analysis_{arch}"]
sys.path.insert(0, os.getcwd()); import tier1_analysis as T
O = f"runs_vit/tier1/analysis_{arch}"; M = T.models(); bad = []; T1 = T.T1
miss = [m["name"] for m in M if not os.path.exists(f"{O}/states/{m['name']}.json")]
if miss: bad.append(("states missing", miss[:5], len(miss)))
div = lambda pat: [d for d in glob.glob(f"{T1}/{pat}") if os.path.exists(d + "/diverged.json")]
kinds = {k: sum(m["kind"] == k for m in M) for k in ("bp_rerun", "bp_ladder", "gn", "ou", "pc", "spc")}
kinds["bp_ladder"] += len(div(f"bp_d{D}_lr3e-3_sched*_s*")); kinds["gn"] += len(div(f"bp_gn99_d{D}_*")); kinds["ou"] += len(div(f"bp_ou_d{D}_*"))
nlen = len({os.path.basename(d).split("_sched")[1].split("_")[0] for d in glob.glob(f"{T1}/bp_d{D}_lr3e-3_sched*_s*")})
prof = os.path.exists(f"{O}/pert_d{D}.json") and not os.path.exists(f"{O}/pert_d{D}.json.smoke_failed")
want = {"bp_rerun": 3, "bp_ladder": 3 * nlen, "gn": 1, "ou": 3 if prof else 0, "pc": 3, "spc": 1}
bad += [(k, kinds[k], "expected", v) for k, v in want.items() if kinds[k] != v]
traj = sum(m["kind"] == "bp_traj" for m in M); bad += [] if traj == 3 * (len(T.TRAJ_STEPS) + len(T.TRAJ_EPOCHS)) else [("trajectory checkpoints", traj)]
for f in (f"pcdev_d{D}.json", f"pert_d{D}.candidate.json", f"cka_d{D}.json", f"disp_d{D}.json", f"noise_d{D}.json", f"credit_d{D}.json"):
    if not os.path.exists(f"{O}/{f}"): bad.append(("missing", f))
r = json.load(open(f"{O}/tier1_report_d{D}.json")) if os.path.exists(f"{O}/tier1_report_d{D}.json") else None
if r is None: bad.append("no report")
else:
    p0 = r["P0"]
    if not (p0["b_pass"] and p0["a_rerun_reproduces_stageA"] and all(p0["a_rerun_reproduces_stageA"].values())): bad.append(("P0 a/b", p0))
    fin = {m["name"]: m["kind"] for m in M}
    need1 = [n for n, k in fin.items() if k in ("pc", "spc", "gn", "ou")]; need2 = [n for n, k in fin.items() if k in ("pc", "gn", "ou")]
    bad += [("P1 missing", n) for n in need1 if n not in r["P1"].get("per_model", {})]
    bad += [("P2 missing", n) for n in need2 if n not in r["P2"].get("per_model", {})]
    bad += [("P0(d) missing", n) for n, k in fin.items() if k == "ou" and n not in p0["d_ou_calibration"]]
    if len(r["P4"]["readings"]) != 8: bad.append(("P4 readings", len(r["P4"]["readings"])))
    if "P5" not in r: bad.append("P5 missing")
    for k in ("P1", "P2", "P3", "P4", "P6"): print("READING", arch, k, {x: r[k].get(x) for x in ("verdict", "claim", "supporting_pairs") if x in r[k]})
lat = [f for f in os.listdir(O) if f.startswith("latent_") and f.endswith(".json")]
nl = nlen + sum(m["kind"] in ("gn", "ou") for m in M)
if len(lat) != nl: bad.append(("latent files", len(lat), "expected", nl))
print("OUTPUT CHECKS", arch, "PASS" if not bad else f"FAIL {bad}"); sys.exit(1 if bad else 0)
PYX
  rc=$?; log "output checks $A_ rc=$rc"; [ $rc -eq 0 ] || FAIL=1
done
log "TIER1 DONE fail=$FAIL"; exit $FAIL
