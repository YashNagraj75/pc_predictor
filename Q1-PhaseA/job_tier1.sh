#!/usr/bin/env bash
# Tier-1 checks (2026-12-16, wiki: Method - Precision rho ablation): GPU gates, smoke, inference on the existing models
# (node displacement / reset / CKA to own init; noise sweep), then BP retrains with per-epoch checkpoints and gain logging
# (seeds 0-2), BP with gradient noise at cosine 0.99 (seeds 0-2), BP lr 1e-2 selection, then the analyses on the new models.
# bash job_tier1.sh <root> <jobdir>.  Resumable: finished runs and analyses are skipped.  Run inside tmux cs1.
set +e; set -u
P="$1"; JOBDIR=$(readlink -f "$2"); mkdir -p "$JOBDIR"; cd "$P/Q1-PhaseA" || exit 2
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
PY="$P/.venv/bin/python"; [ -x "$PY" ] || { echo "PY not found: $PY"; exit 3; }
L="$JOBDIR/sequence.txt"; LOCK=runs_vit/stageA/.gpu.lock
log() { echo "$(date '+%m-%d %H:%M') [tier1] $*" | tee -a "$L"; }
log "start at $(git rev-parse --short HEAD)"
# PC clean-error targets for the matched-error BP checkpoints (3-seed means, findings/48 and /51)
declare -A TARGET=([vit]=0.2123 [resnet]=0.3319) DEP=([vit]=10 [resnet]=20) SUF=([vit]= [resnet]=_rn)

# 1. GPU-vs-CPU gates at the deep depth of each architecture
for A_ in vit resnet; do ARCH=$A_ bash job_stageA.sh "$P" "$JOBDIR" gpugate ${DEP[$A_]}; rc=$?; log "gpu gate $A_ d${DEP[$A_]} rc=$rc"; [ $rc -eq 0 ] || exit 4; done

# 2. smoke: 3 steps of bp_gn99 with epoch checkpoints and gain logging; the realised noise cosine must be 0.99 +- 0.005
S=runs_vit/tier1/smoke_gn99; rm -rf $S
flock -n $LOCK $PY -W ignore train_pred_vit.py --arm bp_gn99 --depth 10 --lr 3e-3 --epochs 25 --split val --seed 0 --max-steps 3 --log-gain 1 --epoch-ckpts 1 --out $S > "$JOBDIR/smoke.log" 2>&1; rc=$?
$PY - "$S" >> "$L" 2>&1 <<'PYX'
import json, sys
log = json.load(open(sys.argv[1] + "/train_log.json"))["log"]; c = [r["noise_cos"] for r in log]; g = [r.get("gain_med") for r in log]
ok = all(abs(x - 0.99) <= 0.005 for x in c) and all(x is not None and x > 0 for x in g)
print("SMOKE noise_cos", c, "gain_med", g, "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
PYX
rc2=$?; log "smoke rc=$rc check=$rc2"; [ $rc -eq 0 ] && [ $rc2 -eq 0 ] || exit 5

# 3. inference on the existing paper models (minutes; the answer on "middle layers diverge" comes from here)
for A_ in vit resnet; do
  O=runs_vit/tier1/analysis_$A_
  for M in disp noise; do
    flock -n $LOCK $PY -W ignore tier1_analysis.py "$P" $M $A_ ${DEP[$A_]} $O > "$JOBDIR/${M}_${A_}_pre.log" 2>&1; rc=$?; log "$M $A_ (existing models) rc=$rc"; [ $rc -eq 0 ] || exit 6
  done
done

# 4. training (each run resumes from its checkpoint if interrupted)
train() {  # arch dir args...
  local A_=$1 d=$2; shift 2
  [ -f "$d/report.json" ] && return 0
  mkdir -p "$(dirname $d)"
  flock -n $LOCK $PY -W ignore train_pred_vit.py --arch $A_ --out "$d" "$@" >> "$d.log" 2>&1; local rc=$?
  log "train $(basename $d) rc=$rc"; return $rc
}
for A_ in vit resnet; do
  D=${DEP[$A_]}; B=runs_vit/tier1${SUF[$A_]}
  for s in 0 1 2; do
    train $A_ $B/bp_d${D}_lr3e-3_e25_full_s${s}_ep --arm bp --depth $D --lr 3e-3 --epochs 25 --split full --seed $s --epoch-ckpts 1 --log-gain 1 || exit 8
  done
  for s in 0 1 2; do
    train $A_ $B/bp_gn99_d${D}_lr3e-3_e25_full_s${s} --arm bp_gn99 --depth $D --lr 3e-3 --epochs 25 --split full --seed $s --log-gain 1 || exit 8
  done
  train $A_ $B/bp_d${D}_lr1e-2_e5_val_s0 --arm bp --depth $D --lr 1e-2 --epochs 5 --split val --seed 0 || exit 8
done

# 5. analyses on the new models: matched-error epochs, latent analysis, then displacement and noise again (adds new models)
for A_ in vit resnet; do
  O=runs_vit/tier1/analysis_$A_
  for M in "epochs ${TARGET[$A_]}" latent disp noise; do
    set -- $M
    flock -n $LOCK $PY -W ignore tier1_analysis.py "$P" $1 $A_ ${DEP[$A_]} $O ${2:-} > "$JOBDIR/${1}_${A_}_post.log" 2>&1; rc=$?; log "$1 $A_ (with tier-1 models) rc=$rc"; [ $rc -eq 0 ] || exit 9
  done
done
log "TIER1 DONE"
