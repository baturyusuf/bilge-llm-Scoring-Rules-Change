"""Scoring rules for likelihood-based multiple-choice evaluation.

All rules use the stored per-option log-likelihoods; none needs another forward pass except
PMI, whose unconditional term is scored once per option during the run.

Cloze rules (option with the highest score wins):

* ``sum``   total log-likelihood of the option
* ``token`` mean log-likelihood per token (tokenizer-dependent)
* ``char``  log-likelihood per Unicode character of the option text
* ``byte``  log-likelihood per UTF-8 byte (Turkish letters ç ğ ı İ ö ş ü take 2 bytes)
* ``word``  log-likelihood per whitespace-separated word
* ``pmi``   log p(option | context) - log p(option | answer label only)

``mcf`` is the letter formulation: the option whose letter has the highest log-probability wins.
"""

from __future__ import annotations

import pandas as pd

CF_RULES = ("sum", "token", "char", "byte", "word", "pmi")
ALL_RULES = CF_RULES + ("mcf",)
ITEM_KEYS = ["model", "dataset", "lang", "item_id"]


def text_lengths(text: str) -> dict[str, int]:
    return {
        "n_chars": len(text),
        "n_bytes": len(text.encode("utf-8")),
        "n_words": max(1, len(text.split())),
    }


def cloze_scores(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per cloze option with a column per cloze rule."""
    cf = raw[raw["formulation"] == "cf"]
    unc = raw[raw["formulation"] == "uncond"][ITEM_KEYS + ["option_idx", "sum_logprob"]]
    unc = unc.rename(columns={"sum_logprob": "uncond_logprob"})
    cf = cf.merge(unc, on=ITEM_KEYS + ["option_idx"], how="left", validate="one_to_one")
    if cf["uncond_logprob"].isna().any():
        raise ValueError("unconditional log-likelihoods are missing for some cloze options")
    lp = cf["sum_logprob"]
    return cf.assign(
        sum=lp,
        token=lp / cf["n_tokens"],
        char=lp / cf["n_chars"],
        byte=lp / cf["n_bytes"],
        word=lp / cf["n_words"],
        pmi=lp - cf["uncond_logprob"],
    )


def _argmax(frame: pd.DataFrame, score: str, rule: str) -> pd.DataFrame:
    idx = frame.groupby(ITEM_KEYS, sort=False)[score].idxmax()
    picked = frame.loc[idx, ITEM_KEYS + ["cluster_id", "gold", "option_idx"]]
    return picked.rename(columns={"option_idx": "pred"}).assign(rule=rule)


def predictions(raw: pd.DataFrame) -> pd.DataFrame:
    """Predicted option and correctness per item and rule."""
    _check_complete(raw)
    parts = []
    if (raw["formulation"] == "cf").any():
        scores = cloze_scores(raw)
        parts += [_argmax(scores, rule, rule) for rule in CF_RULES]
    mcf = raw[raw["formulation"] == "mcf"]
    if len(mcf):
        parts.append(_argmax(mcf, "sum_logprob", "mcf"))
    out = pd.concat(parts, ignore_index=True)
    out["correct"] = (out["pred"] == out["gold"]).astype(int)
    return out


def _check_complete(raw: pd.DataFrame) -> None:
    """Every item must have options 0..n_options-1 exactly once in every formulation."""
    for form, group in raw.groupby("formulation"):
        counts = group.groupby(ITEM_KEYS).agg(count=("option_idx", "count"), nunique=("option_idx", "nunique"),
                                              max=("option_idx", "max"), n_options=("n_options", "first"))
        bad = counts[(counts["count"] != counts["nunique"]) | (counts["max"] + 1 != counts["count"])
                     | (counts["count"] != counts["n_options"])]
        if len(bad):
            raise ValueError(f"{len(bad)} items have missing or duplicated options in formulation {form!r}")
