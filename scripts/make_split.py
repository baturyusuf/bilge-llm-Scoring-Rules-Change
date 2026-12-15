"""Create the passage-level pilot/held-out split of Belebele (run once, before any model is scored).

    python scripts/make_split.py --seed 20261215 --out splits/belebele_passage_split.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scoring_rules.data import BELEBELE_REVISION, load_belebele, passage_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fraction", type=float, default=1 / 3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tr-path", type=Path, default=None, help="local copy of data/tur_Latn.jsonl")
    ap.add_argument("--en-path", type=Path, default=None, help="local copy of data/eng_Latn.jsonl")
    args = ap.parse_args()

    tr = load_belebele("tr", args.tr_path)
    en = load_belebele("en", args.en_path)
    if {it.item_id for it in tr} != {it.item_id for it in en}:
        raise SystemExit("Turkish and English Belebele items do not match")
    en_gold = {it.item_id: it.gold for it in en}
    if any(en_gold[it.item_id] != it.gold for it in tr):
        raise SystemExit("Turkish and English answer keys differ")

    assignment = passage_split((it.cluster_id for it in tr), seed=args.seed, pilot_fraction=args.fraction)
    items_per_subset = Counter(assignment[it.cluster_id] for it in tr)
    clusters_per_subset = Counter(assignment.values())
    payload = {
        "dataset": "facebook/belebele",
        "revision": BELEBELE_REVISION,
        "unit": "passage source link (cluster_id)",
        "seed": args.seed,
        "pilot_fraction": args.fraction,
        "clusters": dict(sorted(clusters_per_subset.items())),
        "items_per_language": dict(sorted(items_per_subset.items())),
        "assignment": dict(sorted(assignment.items())),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"clusters: {payload['clusters']}  items per language: {payload['items_per_language']}")
    print(f"sha256 {digest}  {args.out}")


if __name__ == "__main__":
    main()
