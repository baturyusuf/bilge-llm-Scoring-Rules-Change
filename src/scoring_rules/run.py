"""Score every configured task with one model and store per-option log-likelihoods.

    python -m scoring_rules.run --config configs/pilot.toml --model bilge-9b

Output: ``<output_dir>/raw/<model>__<dataset>__<lang>.parquet`` (one row per option and
formulation) and ``<output_dir>/raw/<model>__meta.json``. Finished files are skipped, so an
interrupted run can be restarted with the same command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import data as D
from .prompts import TEMPLATE_VERSION, continuation, requests_for, unconditional_context
from .rules import text_lengths


def load_config(path: Path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def model_entry(cfg: dict, key: str) -> dict:
    for m in cfg["models"]:
        if m["key"] == key:
            return m
    raise SystemExit(f"model {key!r} is not in the config; choose from {[m['key'] for m in cfg['models']]}")


def task_items(cfg: dict, task: dict, lang: str, root: Path) -> tuple[list[D.MCItem], list[D.MCItem]]:
    """(items to score, full item pool of the dataset in this language)."""
    pool = D.LOADERS[task["dataset"]](lang)
    split = None
    if task.get("subset", "all") != "all":
        split = D.load_split(root / cfg["run"]["split_file"])
    items = D.select_subset(pool, task.get("subset", "all"), split)
    if task.get("sample_n"):
        items = D.sample_items(items, task["sample_n"], seed=cfg["run"]["seed"])
    return items, pool


def subject_shot_picker(pool: list[D.MCItem], k: int):
    """MMLU convention: the first k dev items of the item's own subject (ids look like 'subject/split/n')."""
    by_subject: dict[str, list[D.MCItem]] = {}
    for p in pool:
        by_subject.setdefault(p.item_id.split("/")[0], []).append(p)
    for items in by_subject.values():
        items.sort(key=lambda it: int(it.item_id.rsplit("/", 1)[1]))

    def pick(item: D.MCItem) -> list[D.MCItem]:
        shots = by_subject.get(item.item_id.split("/")[0], [])[:k]
        if len(shots) < k:
            raise ValueError(f"fewer than {k} dev items for {item.item_id}")
        return shots
    return pick


def shot_picker(pool: list[D.MCItem], k: int, seed: int):
    """Deterministic k demonstrations per item from the pool, never the item itself."""
    def pick(item: D.MCItem) -> list[D.MCItem]:
        h = int(hashlib.sha1(f"{seed}:{item.item_id}".encode()).hexdigest()[:12], 16)
        candidates = [p for p in pool if p.item_id != item.item_id]
        return random.Random(h).sample(candidates, k)
    return pick


def score_items(scorer, items: list[D.MCItem], formulations: list[str], base: dict, chunk: int = 32,
                token_budget: int = 6000, max_seqs: int = 64, shots_for=None) -> list[dict]:
    """Score ``chunk`` items per call; their sequences are packed into token-budgeted batches."""
    rows: list[dict] = []
    t0 = time.time()
    for start in range(0, len(items), chunk):
        part = items[start : start + chunk]
        requests = [(item, form, *requests_for(item, form, shots_for(item) if shots_for else None))
                    for item in part for form in formulations]
        groups = [(context, conts) for _, _, context, conts, _ in requests]
        scored = scorer.score_many(groups, token_budget=token_budget, max_seqs=max_seqs)
        for (item, form, _, conts, texts), group in zip(requests, scored):
            common = {**base, "item_id": item.item_id, "cluster_id": item.cluster_id, "gold": item.gold,
                      "n_options": len(item.options)}
            for idx, (cont, text, s) in enumerate(zip(conts, texts, group)):
                rows.append({**common, "formulation": form, "option_idx": idx, "option_text": text,
                             "continuation": cont, **text_lengths(text), **_scored(s)})
        print(f"  {min(start + chunk, len(items))}/{len(items)} items  {time.time() - t0:.0f}s", flush=True)
    if "cf" in formulations:
        rows += _unconditional(scorer, items, base, token_budget, max_seqs)
    return rows


def _unconditional(scorer, items: list[D.MCItem], base: dict, token_budget: int = 6000,
                   max_seqs: int = 64) -> list[dict]:
    """log p(option | answer label) for PMI, scored once per distinct option text."""
    lang = base["lang"]
    texts = sorted({opt for it in items for opt in it.options})
    group = (unconditional_context(lang), [continuation(t) for t in texts])
    scored = dict(zip(texts, scorer.score_many([group], token_budget=token_budget, max_seqs=max_seqs)[0]))
    rows = []
    for item in items:
        for idx, text in enumerate(item.options):
            rows.append({**base, "item_id": item.item_id, "cluster_id": item.cluster_id, "gold": item.gold,
                         "n_options": len(item.options), "formulation": "uncond", "option_idx": idx, "option_text": text,
                         "continuation": continuation(text), **text_lengths(text), **_scored(scored[text])})
    return rows


def _scored(s) -> dict:
    out = {"sum_logprob": s.sum_logprob, "token_logprobs": s.token_logprobs, "n_tokens": s.n_tokens,
           "is_greedy": s.is_greedy, "context_tokens": s.context_tokens, "boundary_mismatch": s.boundary_mismatch}
    if s.sum_logprob_fp32 is not None:
        out.update(sum_logprob_fp32=s.sum_logprob_fp32, token_logprobs_fp32=s.token_logprobs_fp32,
                   is_greedy_fp32=s.is_greedy_fp32)
    return out


def resolved_revision(hf_id: str, revision: str | None) -> str | None:
    """Commit sha of the Hub snapshot the model files were loaded from."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(hf_id, "config.json", revision=revision))
    return path.parent.name if path.parent.parent.name == "snapshots" else None


def environment(scorer, entry: dict, cfg: dict, root: Path) -> dict:
    import torch
    import transformers

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    return {
        "model_key": entry["key"],
        "hf_id": entry["hf_id"],
        "revision_requested": entry.get("revision"),
        "revision_loaded": resolved_revision(entry["hf_id"], entry.get("revision")),
        "dtype": cfg["run"]["dtype"],
        "attn_implementation": entry.get("attn_implementation"),
        "hub_kernels": bool(getattr(scorer.model, "use_kernels", False)),
        "template": TEMPLATE_VERSION,
        "datasets": D.DATASET_SOURCES,
        "harness_commit": commit,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N items per task (smoke test)")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--token-budget", type=int, default=6000, help="max padded tokens per forward pass")
    ap.add_argument("--max-seqs", type=int, default=64, help="max sequences per forward pass")
    ap.add_argument("--gpu-mem-gib", type=float, default=None,
                    help="GPU memory for weights; the remaining layers stay in CPU memory (offloading)")
    ap.add_argument("--cpu-mem-gib", type=float, default=26.0)
    ap.add_argument("--only", nargs="*", default=None, help="run only these task names")
    args = ap.parse_args()

    root = args.config.resolve().parent.parent
    cfg = load_config(args.config)
    entry = model_entry(cfg, args.model)
    out_dir = root / cfg["run"]["output_dir"] / "raw"
    if args.limit:
        out_dir = out_dir.parent / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    from .lm import LogLikScorer

    print(f"loading {entry['hf_id']} @ {entry.get('revision')}", flush=True)
    max_memory = {0: f"{args.gpu_mem_gib}GiB", "cpu": f"{args.cpu_mem_gib}GiB"} if args.gpu_mem_gib else None
    scorer = LogLikScorer.from_pretrained(entry["hf_id"], revision=entry.get("revision"), dtype=cfg["run"]["dtype"],
                                          attn_implementation=entry.get("attn_implementation"),
                                          max_batch=args.max_batch, max_memory=max_memory,
                                          fp32_logits=cfg["run"].get("fp32_logits", False))
    meta = environment(scorer, entry, cfg, root)
    meta["batching"] = {"mode": "left-padded multi-item", "token_budget": args.token_budget,
                        "max_seqs": args.max_seqs, "max_memory": max_memory,
                        "device_map": sorted(set(map(str, getattr(scorer.model, "hf_device_map", {}).values())))}
    if entry.get("revision") and meta["revision_loaded"] and meta["revision_loaded"] != entry["revision"]:
        raise SystemExit(f"loaded revision {meta['revision_loaded']} differs from the pinned {entry['revision']}")

    tasks = [t for t in cfg["tasks"] if not args.only or t.get("name", t["dataset"]) in args.only]
    for task in tasks:
        name = task.get("name", task["dataset"])
        for lang in task["langs"]:
            path = out_dir / f"{entry['key']}__{name}__{lang}.parquet"
            if path.exists():
                print(f"skip {path.name} (exists)")
                continue
            items, pool = task_items(cfg, task, lang, root)
            if args.limit:
                items = items[: args.limit]
            shots = task.get("shots", 0)
            picker = None
            if shots and task.get("shot_pool") == "dev_same_subject":
                picker = subject_shot_picker(D.load_global_mmlu(lang, split="dev"), shots)
            elif shots:
                picker = shot_picker(pool, shots, cfg["run"]["seed"])
            print(f"{entry['key']} {name} {lang}: {len(items)} items, {shots}-shot", flush=True)
            base = {"model": entry["key"], "dataset": name, "lang": lang, "template": TEMPLATE_VERSION, "shots": shots}
            rows = score_items(scorer, items, task["formulations"], base,
                               token_budget=args.token_budget, max_seqs=args.max_seqs, shots_for=picker)
            pd.DataFrame(rows).to_parquet(path, index=False)
            print(f"wrote {path}", flush=True)

    meta["fp32_logits"] = scorer.fp32_logits
    if scorer.fp32_logits:
        meta["fp32_check"] = scorer.fp32_check
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out_dir / f"{entry['key']}__meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
