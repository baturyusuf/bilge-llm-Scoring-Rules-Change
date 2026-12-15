#!/usr/bin/env bash
# Run scoring jobs on a Colab VM through the Colab CLI (Linux/WSL), then fetch the results.
#
#   BUNDLE=/path/repo.bundle COMMIT=<sha> HF_TOKEN_FILE=~/.cache/huggingface/token \
#   OUT=/path/results scripts/colab_pilot.sh L4 configs/pilot.toml bilge-9b gemma2-9b qwen3-8b
#
# Use "cpu" instead of a GPU name for a CPU runtime. LIMIT=N scores only N items per task.
# The code is shipped as a git bundle of COMMIT (create it with `git bundle create repo.bundle HEAD`),
# so the run records exactly which commit produced the results. The Hugging Face token is copied
# to the VM as a file, never passed on a command line, and deleted before the VM is released.
set -euo pipefail

GPU=${1:?gpu: T4, L4, G4, A100, H100 or cpu}
CONFIG=${2:?config path inside the repository}
shift 2
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || { echo "no models given" >&2; exit 2; }
: "${BUNDLE:?set BUNDLE to a git bundle of the commit to run}"
: "${COMMIT:?set COMMIT to the commit sha to check out}"
HF_TOKEN_FILE=${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}
OUT=${OUT:-$PWD/results/colab}
SESSION=${SESSION:-pilot-${COMMIT:0:7}-$(date +%H%M%S)}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
[ -f "$HF_TOKEN_FILE" ] || { echo "no Hugging Face token file at $HF_TOKEN_FILE" >&2; exit 2; }

gpu_flag=()
[ "$GPU" != "cpu" ] && gpu_flag=(--gpu "$GPU")

remote() {  # remote <timeout-seconds> <bash script>: runs a bash cell in the session's kernel
    printf '%%%%bash\nset -euo pipefail\n%s\n' "$2" | colab exec -s "$SESSION" --timeout "$1"
}

cleanup() {
    echo "[colab_pilot] removing token and stopping $SESSION"
    remote 60 'rm -f /root/.cache/huggingface/token' >/dev/null 2>&1 || true
    colab stop -s "$SESSION" || true
}

echo "[colab_pilot] session $SESSION ($GPU), commit $COMMIT"
colab new -s "$SESSION" "${gpu_flag[@]}"
trap cleanup EXIT

remote 60 'mkdir -p /root/.cache/huggingface'
colab upload -s "$SESSION" "$HF_TOKEN_FILE" /root/.cache/huggingface/token
colab upload -s "$SESSION" "$BUNDLE" /content/repo.bundle
remote 1800 "
cd /content
rm -rf repo
git clone -q repo.bundle repo
cd repo
git checkout -q $COMMIT
git log -1 --format='code: %H %s'
pip install -q -e .
python -c 'import torch, transformers; print(\"torch\", torch.__version__, \"| transformers\", transformers.__version__, \"| cuda\", torch.cuda.is_available())'
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo 'no GPU'
"

fetch() {
    remote 600 "cd /content/repo && tar czf /content/results.tgz results"
    mkdir -p "$OUT/$SESSION"
    colab download -s "$SESSION" /content/results.tgz "$OUT/$SESSION/results.tgz"
    tar xzf "$OUT/$SESSION/results.tgz" -C "$OUT/$SESSION"
    echo "[colab_pilot] results in $OUT/$SESSION/results"
}

for model in "${MODELS[@]}"; do
    echo "[colab_pilot] scoring $model"
    remote 0 "cd /content/repo && python -m scoring_rules.run --config $CONFIG --model $model $LIMIT_ARG"
    fetch  # after every model, so a lost VM costs at most one model
    remote 300 'rm -rf /root/.cache/huggingface/hub/models--*; df -h /root | tail -1'  # free disk for the next model
    colab usage | head -2 || true
done
