"""Score every extension model in turn (docs/extension_protocol.md) and copy the results to Google
Drive after each one. Meant for a Colab GPU runtime with Drive mounted and HF_TOKEN set.

    python scripts/run_extension.py [--save /content/drive/MyDrive/bilge-scoring-rules/extension_results.tgz]

Result files written without float32 log-probabilities (an earlier version of the run) are removed
first; finished files with them are kept, so the script can be restarted after an interruption.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CONFIG = "configs/extension.toml"
OUT = Path("results/extension")
MODELS = ["bilge-9b", "gemma2-9b", "qwen3-8b",  # main study, now on every task
          "llama3.1-8b", "turkish-llama-8b", "mistral-7b", "olmo3-7b", "eurollm-9b", "qwen3.5-9b"]


def drop_files_without_fp32() -> None:
    import pyarrow.parquet as pq

    for f in sorted((OUT / "raw").glob("*.parquet")):
        if "sum_logprob_fp32" not in pq.read_schema(f).names:
            print(f"removing {f.name} (no float32 log-probabilities)", flush=True)
            f.unlink()


def save(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "czf", str(target), str(OUT)], check=True)
    print(f"saved {target} ({target.stat().st_size} bytes)", flush=True)


def letter_ties(model: str) -> None:
    """Share of Global-MMLU Turkish items whose best letters tie, in bfloat16 and float32 logits."""
    import pandas as pd

    path = OUT / "raw" / f"{model}__global_mmlu__tr.parquet"
    meta = OUT / "raw" / f"{model}__meta.json"
    if meta.exists():
        print(f"  fp32_check: {json.loads(meta.read_text()).get('fp32_check')}", flush=True)
    if not path.exists():
        return
    d = pd.read_parquet(path, columns=["item_id", "formulation", "option_idx", "sum_logprob", "sum_logprob_fp32"])
    d = d[d.formulation == "mcf"]
    for col in ("sum_logprob", "sum_logprob_fp32"):
        x = d.pivot(index="item_id", columns="option_idx", values=col)
        tied = (x.eq(x.max(axis=1), axis=0).sum(axis=1) > 1).mean()
        print(f"  letter ties, {col}: {100 * tied:.1f}% of items", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", type=Path, default=Path("/content/drive/MyDrive/bilge-scoring-rules/extension_results.tgz"))
    ap.add_argument("--models", nargs="*", default=MODELS)
    args = ap.parse_args()

    drop_files_without_fp32()
    for model in args.models:
        start = time.time()
        code = subprocess.run([sys.executable, "-m", "scoring_rules.run", "--config", CONFIG, "--model", model]).returncode
        print(f"== {model}: exit code {code}, {time.time() - start:.0f} s", flush=True)
        save(args.save)
        letter_ties(model)
        for d in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--*")):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
