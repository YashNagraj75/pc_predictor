#!/usr/bin/env bash
# Fresh rented GPU box -> job_cheap.sh in tmux "cheap" and the results backup in tmux "backup".
#   bash setup_cheap_box.sh <commit_sha> <cheap_inputs.tgz> <sha256 of it>     (safe to run again)
set -euo pipefail
NAME=${NAME:-a6000-cheap}; RUNS=${RUNS:-10:0 5:0}     # backup folder name; T:seed list
SHA="$1"; IN="$2"; INSHA="$3"; R=$HOME/pc_predictor; J=$HOME/jobs/cheap; mkdir -p "$J"
command -v tmux >/dev/null && command -v rsync >/dev/null || { S=$([ $(id -u) = 0 ] || echo sudo); $S apt-get -qq update; $S apt-get -qq install -y tmux rsync git curl; }
echo "$INSHA  $IN" | sha256sum -c -
[ -d $R/.git ] || git clone -q https://github.com/YashNagraj75/pc_predictor.git $R
cd $R; git fetch -q origin; git checkout -q "$SHA"; echo "repo at $(git rev-parse --short HEAD)"
command -v uv >/dev/null || python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH="$HOME/.local/bin:$PATH"
[ -x .venv/bin/python ] || uv venv -q --python 3.13 .venv
uv pip install -q --python .venv/bin/python "jax[cuda12]==0.11.0" equinox==0.13.8 optax==0.2.8 numpy==2.5.3 scipy==1.18.1 scikit-learn==1.9.1 jaxtyping==0.3.11
.venv/bin/python -c "import jax; d = jax.devices(); print('jax', jax.__version__, d); assert d[0].platform == 'gpu'"
mkdir -p Q1-PhaseA/runs_vit data/cifar10; tar xzf "$IN" -C Q1-PhaseA/runs_vit
check() { ( cd data/cifar10/cifar-10-batches-py 2>/dev/null && sha256sum --quiet -c - <<'X'
54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd  data_batch_1
766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8  data_batch_2
0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9  data_batch_3
3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b  data_batch_4
d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154  data_batch_5
f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831  test_batch
X
); }
check || { curl -fsSL --retry 3 -o /tmp/c10.tgz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz; tar xzf /tmp/c10.tgz -C data/cifar10; check; }
echo "CIFAR-10 verified"
tmux has-session -t cheap 2>/dev/null || tmux new-session -d -s cheap "RUNS='$RUNS' bash $R/Q1-PhaseA/job_cheap.sh $R $J 2>&1 | tee -a $J/console.log; exec bash"
[ -f $HOME/.ssh/pcp_runs_deploy ] || { mkdir -p $HOME/.ssh; chmod 700 $HOME/.ssh; ssh-keygen -q -t ed25519 -N '' -C "$(hostname)-cheap" -f $HOME/.ssh/pcp_runs_deploy; }
tmux has-session -t backup 2>/dev/null || tmux new-session -d -s backup "cd $J && SUB=cheap DONE='CHEAP DONE' bash $R/tools/backup_push.sh $NAME $J/sequence.txt; exec bash"
sleep 20; echo "== sequence"; cat $J/sequence.txt; echo "== deploy key (public half; add with write access to pc_predictor-runs)"; cat $HOME/.ssh/pcp_runs_deploy.pub
