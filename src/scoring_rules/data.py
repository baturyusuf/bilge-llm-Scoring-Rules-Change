"""Dataset loaders. Every source file is pinned to an exact Hugging Face Hub revision.

Items are returned as :class:`MCItem`. For paired datasets the same ``item_id`` is used in
every language, so Turkish and English versions of one question can be matched.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

BELEBELE_REPO = "facebook/belebele"
BELEBELE_REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
BELEBELE_FILES = {"tr": "data/tur_Latn.jsonl", "en": "data/eng_Latn.jsonl"}

ARC_TR_REPO = "BILGEM-AI/ARC-Challenge-TR"
ARC_TR_REVISION = "c861177dbfa6cdd98a84e8d3c5d9a4c939e0ed33"
ARC_TR_FILE = "ARC-Challenge-TR.json"

DATASET_SOURCES = {
    "belebele": {"repo": BELEBELE_REPO, "revision": BELEBELE_REVISION},
    "arc_c": {"repo": ARC_TR_REPO, "revision": ARC_TR_REVISION},
}


@dataclass(frozen=True)
class MCItem:
    dataset: str
    lang: str
    item_id: str
    cluster_id: str
    question: str
    options: tuple[str, ...]
    gold: int
    passage: str | None = None


def _download(repo_id: str, filename: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, repo_type="dataset"))


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- Belebele

def parse_belebele(records: Iterable[dict], lang: str) -> list[MCItem]:
    items = []
    for r in records:
        options = tuple(r[f"mc_answer{k}"] for k in range(1, 5))
        items.append(
            MCItem(
                dataset="belebele",
                lang=lang,
                item_id=f"{r['link']}#{r['question_number']}",
                cluster_id=r["link"],
                passage=r["flores_passage"],
                question=r["question"],
                options=options,
                gold=int(r["correct_answer_num"]) - 1,
            )
        )
    return items


def load_belebele(lang: str, path: Path | None = None) -> list[MCItem]:
    if lang not in BELEBELE_FILES:
        raise ValueError(f"Belebele language not configured: {lang}")
    path = path or _download(BELEBELE_REPO, BELEBELE_FILES[lang], BELEBELE_REVISION)
    return parse_belebele(_read_jsonl(path), lang)


# ---------------------------------------------------------------- ARC-Challenge (TR + EN)

def parse_arc_tr(records: Iterable[dict], lang: str) -> list[MCItem]:
    """ARC-Challenge test set from BILGEM-AI/ARC-Challenge-TR.

    The file keeps the English original next to the Turkish translation, so ``lang='en'``
    returns the original items and ``lang='tr'`` the translated ones, with the same ids.
    """
    if lang not in ("tr", "en"):
        raise ValueError(f"ARC language not configured: {lang}")
    items = []
    for r in records:
        if lang == "tr":
            question, choices = r["question translated"], r["choices translated"]
        else:
            question, choices = r["question"], r["choices"]
        labels = list(choices["label"])
        if labels != list(r["choices"]["label"]):
            raise ValueError(f"Translated labels differ from the original for {r['id']}")
        if len(choices["text"]) != len(labels):
            raise ValueError(f"Label/text count mismatch for {r['id']}")
        items.append(
            MCItem(
                dataset="arc_c",
                lang=lang,
                item_id=r["id"],
                cluster_id=r["id"],
                question=question,
                options=tuple(choices["text"]),
                gold=labels.index(r["answerKey"]),
            )
        )
    return items


def load_arc_tr(lang: str, path: Path | None = None) -> list[MCItem]:
    path = path or _download(ARC_TR_REPO, ARC_TR_FILE, ARC_TR_REVISION)
    with open(path, encoding="utf-8") as fh:
        return parse_arc_tr(json.load(fh), lang)


LOADERS = {"belebele": load_belebele, "arc_c": load_arc_tr}


# ---------------------------------------------------------------- passage-level split

def passage_split(cluster_ids: Iterable[str], seed: int, pilot_fraction: float = 1 / 3) -> dict[str, str]:
    """Assign whole passages (clusters) to 'pilot' or 'heldout'.

    Questions that share a passage are never split across subsets, so pilot results
    cannot leak into the held-out evaluation through a shared passage.
    """
    unique = sorted(set(cluster_ids))
    rng = random.Random(seed)
    rng.shuffle(unique)
    n_pilot = round(len(unique) * pilot_fraction)
    return {cid: ("pilot" if i < n_pilot else "heldout") for i, cid in enumerate(unique)}


def load_split(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["assignment"]


def select_subset(items: list[MCItem], subset: str, split: dict[str, str] | None) -> list[MCItem]:
    if subset == "all":
        return items
    if split is None:
        raise ValueError(f"subset={subset!r} needs a split file")
    missing = {it.cluster_id for it in items} - set(split)
    if missing:
        raise ValueError(f"{len(missing)} clusters are not in the split file")
    return [it for it in items if split[it.cluster_id] == subset]
