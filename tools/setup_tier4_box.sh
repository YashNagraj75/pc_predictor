#!/usr/bin/env bash
# Fresh rented GPU box -> a tier-4 job running in tmux.  bash setup_tier4_box.sh <commit_sha> [inputs.tgz] [cifar.tgz] [inputs_s2.tgz]
#   Env: JOB (default job_tier4r.sh, the repair test), SESS (tmux session, default t4r), JN (job folder name, default tier4r).
#   Clones the public repo at <commit_sha>, builds the pinned venv (the A4000 host's versions), unpacks the V0 encoders and
#   stage-A predictors and CIFAR-10 (verified against the A4000 host's sha256), then starts $JOB in tmux $SESS.
set -euo pipefail
JOB=${JOB:-job_tier4r.sh}; SESS=${SESS:-t4r}; JN=${JN:-tier4r}; SHA="$1"; IN="${2:-$HOME/t4_inputs.tgz}"; CI="${3:-$HOME/t4_cifar.tgz}"; I2="${4:-$HOME/t4_inputs_s2.tgz}"; R=$HOME/pc_predictor
[ -d $R/.git ] || git clone -q https://github.com/YashNagraj75/pc_predictor.git $R
cd $R && git fetch -q origin && git checkout -q "$SHA" && echo "repo at $(git rev-parse --short HEAD)"
command -v uv >/dev/null || pip3 install -q uv
[ -x .venv/bin/python ] || uv venv -q --python 3.13 .venv
uv pip install -q --python .venv/bin/python "jax[cuda12]==0.11.0" equinox==0.13.8 optax==0.2.8 numpy==2.5.3 scipy==1.18.1 scikit-learn==1.9.1 jaxtyping==0.3.11
.venv/bin/python -c "import jax; d = jax.devices(); print('jax', jax.__version__, d); assert d[0].platform == 'gpu'"
echo "38e4b614dff8dfa8c601ea3bf05cd22cf3e51a9170bf87e780873ea4c66d07af  $IN" | sha256sum -c -
echo "79372b68a6aa6d119a344947c934abc90aaaaa7684910495e7a38783a2f3fdba  $CI" | sha256sum -c -
[ -f "$I2" ] && echo "09ec8248c85dd7342a8240c5048cab2e5737d045349b5cccfedf13fe79aa3e42  $I2" | sha256sum -c -
mkdir -p Q1-PhaseA/runs_vit data && tar xzf "$IN" -C Q1-PhaseA/runs_vit && tar xzf "$CI" -C data
[ -f "$I2" ] && tar xzf "$I2" -C Q1-PhaseA/runs_vit || echo "seed-2 inputs not present yet (optional; unpack later before seed 2 starts)"
( cd data/cifar10/cifar-10-batches-py && sha256sum -c - <<'EOF'
54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd  data_batch_1
766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8  data_batch_2
0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9  data_batch_3
3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b  data_batch_4
d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154  data_batch_5
f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831  test_batch
EOF
)
ls Q1-PhaseA/runs_vit/stageA Q1-PhaseA/runs_vit/v0_d6_s0
command -v tmux >/dev/null || { sudo apt-get -qq update && sudo apt-get -qq install -y tmux; }
J=$HOME/jobs/$JN; mkdir -p $J
tmux new-session -d -s $SESS "bash $R/Q1-PhaseA/$JOB $R $J 2>&1 | tee -a $J/console.log; echo JOB EXIT \$? | tee -a $J/console.log; exec bash"
sleep 5; echo "$JOB started in tmux $SESS; log $J/sequence.txt"; cat $J/sequence.txt 2>/dev/null || true
