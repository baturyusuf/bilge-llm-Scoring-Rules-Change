"""Download the weights of the configured models at their pinned revisions (no other formats).

    python scripts/prefetch_models.py configs/pilot.toml
"""

from __future__ import annotations

import sys
import time
import tomllib

from huggingface_hub import snapshot_download

PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"]


def main() -> None:
    with open(sys.argv[1], "rb") as fh:
        cfg = tomllib.load(fh)
    for m in cfg["models"]:
        t0 = time.time()
        print(f"downloading {m['hf_id']} @ {m['revision'][:7]}", flush=True)
        path = snapshot_download(m["hf_id"], revision=m["revision"], allow_patterns=PATTERNS)
        print(f"done {m['key']} in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
