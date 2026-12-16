#!/usr/bin/env bash
# Score every model of a config on the local GPU (CPU offloading), then run the analysis module.
# Finished task files are skipped on a rerun. On CUDA out-of-memory a model is retried with less GPU
# memory for weights, a smaller token budget and fewer sequences per batch.
#   bash scripts/local_run.sh configs/main.toml scoring_rules.analyze_main
set -u
cd "$(dirname "$0")/.."
CONFIG=${1:?config}
ANALYZE=${2:?analysis module, e.g. scoring_rules.analyze_main}
PY=${PY:-.venv/Scripts/python.exe}
OUT=$("$PY" -c "import tomllib,sys; print(tomllib.load(open(sys.argv[1],'rb'))['run']['output_dir'])" "$CONFIG")
MODELS=$("$PY" -c "import tomllib,sys; print(' '.join(m['key'] for m in tomllib.load(open(sys.argv[1],'rb'))['models']))" "$CONFIG")
LOG=$OUT/local_run.log
mkdir -p "$OUT"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(stamp) job start, config $CONFIG, commit $(git rev-parse --short HEAD)" >> "$LOG"

for model in $MODELS; do
    done_ok=0
    for setting in "4.5 4000 64" "3.5 2500 32" "2.5 1500 16"; do
        set -- $setting
        echo "$(stamp) START $model gpu_mem=${1}GiB token_budget=$2 max_seqs=$3" >> "$LOG"
        "$PY" -m scoring_rules.run --config "$CONFIG" --model "$model" \
            --gpu-mem-gib "$1" --token-budget "$2" --max-seqs "$3" >> "$LOG" 2>&1
        rc=$?
        if [ $rc -eq 0 ]; then echo "$(stamp) DONE $model" >> "$LOG"; done_ok=1; break; fi
        if tail -n 60 "$LOG" | grep -q -i -E "out of memory|OutOfMemoryError"; then
            echo "$(stamp) OOM $model, retrying with smaller settings" >> "$LOG"
            continue
        fi
        echo "$(stamp) FAILED $model (exit $rc)" >> "$LOG"
        exit $rc
    done
    [ $done_ok -eq 1 ] || { echo "$(stamp) FAILED $model (out of memory at every setting)" >> "$LOG"; exit 1; }
done

echo "$(stamp) ALL MODELS DONE" >> "$LOG"
"$PY" -m "$ANALYZE" --config "$CONFIG" >> "$LOG" 2>&1 \
    && echo "$(stamp) ANALYSIS DONE" >> "$LOG" || { echo "$(stamp) ANALYSIS FAILED" >> "$LOG"; exit 1; }
