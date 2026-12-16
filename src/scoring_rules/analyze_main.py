"""Confirmatory analysis of the main study (docs/main_protocol.md).

    python -m scoring_rules.analyze_main --config configs/main.toml

Contrasts compare the accuracy gap between two models under two scoring choices:

    I = (acc_a,x - acc_b,x) - (acc_a,char - acc_b,char)

where x is the letter formulation (``mcf``; hypothesis H1) or one of the other cloze rules
(sum, token, byte, word, pmi; H2). H3 compares the same contrasts between Turkish and English
on the paired items: I_tr - I_en (H3a for the format, H3b for the rules).

Every contrast gets a verdict:
    meaningful   |I| >= 3 points and Holm-adjusted p < 0.05 within its family
    equivalent   the 90% interval lies inside +/- 2 points
    small        Holm p < 0.05 but |I| < 3 and not equivalent
    inconclusive otherwise
A hypothesis is supported when at least one of its contrasts is meaningful.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import (accuracy_table, cluster_bootstrap, correctness_matrix, describe, flip_table, holm,
                      md_table, ranking_table, tokenization_table)
from .rules import predictions
from .run import load_config

REFERENCE_RULE = "char"
ALT_RULES = ("sum", "token", "byte", "word", "pmi")
MEANINGFUL_POINTS = 3.0
EQUIVALENCE_MARGIN = 2.0
ALPHA = 0.05


def verdict(row: pd.Series) -> str:
    if abs(row["estimate"]) >= MEANINGFUL_POINTS and row["p_holm"] < ALPHA:
        return "meaningful"
    if row["ci90_low"] > -EQUIVALENCE_MARGIN and row["ci90_high"] < EQUIVALENCE_MARGIN:
        return "equivalent"
    if row["p_holm"] < ALPHA:
        return "small"
    return "inconclusive"


def contrasts(X: pd.DataFrame, boot: np.ndarray, dataset: str) -> pd.DataFrame:
    col = {c: i for i, c in enumerate(X.columns)}
    point = X.mean().to_numpy()
    models = sorted({c[0] for c in X.columns})
    langs = [l for l in ("tr", "en") if any(c[1] == l for c in X.columns)]

    def gap(a: str, b: str, lang: str, rule: str):
        i, j = col[(a, lang, rule)], col[(b, lang, rule)]
        return point[i] - point[j], boot[:, i] - boot[:, j]

    def contrast(a, b, lang, x):
        gx, bx = gap(a, b, lang, x)
        gr, br = gap(a, b, lang, REFERENCE_RULE)
        return gx - gr, bx - br

    rows, values = [], {}
    for lang in langs:
        for a, b in itertools.combinations(models, 2):
            for x in ("mcf",) + ALT_RULES:
                if (a, lang, x) not in col:
                    continue
                p, bt = contrast(a, b, lang, x)
                values[(lang, a, b, x)] = (p, bt)
                family = f"H1_{lang}" if x == "mcf" else f"H2_{lang}"
                rows.append({"dataset": dataset, "family": family, "lang": lang, "model_a": a, "model_b": b,
                             "choice": x, **describe(p, bt)})
    if {"tr", "en"} <= set(langs):
        for (lang, a, b, x), (p_tr, b_tr) in list(values.items()):
            if lang != "tr" or ("en", a, b, x) not in values:
                continue
            p_en, b_en = values[("en", a, b, x)]
            family = "H3a" if x == "mcf" else "H3b"
            rows.append({"dataset": dataset, "family": family, "lang": "tr-en", "model_a": a, "model_b": b,
                         "choice": x, **describe(p_tr - p_en, b_tr - b_en)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby("family", group_keys=False)["p"].apply(holm)
        out["verdict"] = out.apply(verdict, axis=1)
    return out


def hypothesis_summary(primary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for family, g in primary.groupby("family", sort=True):
        rows.append({"hypothesis": family, "contrasts": len(g),
                     "meaningful": int((g["verdict"] == "meaningful").sum()),
                     "equivalent": int((g["verdict"] == "equivalent").sum()),
                     "small": int((g["verdict"] == "small").sum()),
                     "inconclusive": int((g["verdict"] == "inconclusive").sum()),
                     "supported": bool((g["verdict"] == "meaningful").any())})
    return pd.DataFrame(rows)


def replication(primary: pd.DataFrame, secondary: pd.DataFrame) -> pd.DataFrame:
    """Direction agreement of the meaningful primary contrasts in a secondary dataset (no new tests)."""
    keys = ["family", "lang", "model_a", "model_b", "choice"]
    hits = primary[primary["verdict"] == "meaningful"][keys + ["estimate"]]
    merged = hits.merge(secondary[keys + ["dataset", "estimate", "ci_low", "ci_high"]], on=keys,
                        suffixes=("_primary", "_secondary"))
    merged["same_direction"] = np.sign(merged["estimate_primary"]) == np.sign(merged["estimate_secondary"])
    merged["ci_excludes_zero"] = (merged["ci_low"] > 0) | (merged["ci_high"] < 0)
    return merged


def analyze(raw: pd.DataFrame, cfg: dict) -> tuple[dict, dict[str, pd.DataFrame]]:
    seed, replicates = cfg["run"]["seed"], cfg["run"].get("bootstrap_replicates", 10000)
    roles = {t.get("name", t["dataset"]): t.get("role", "") for t in cfg["tasks"]}
    pred = predictions(raw)
    acc, rank, con = [], [], []
    for dataset in sorted(pred["dataset"].unique()):
        X, clusters = correctness_matrix(pred, dataset)
        boot = cluster_bootstrap(X, clusters, replicates, seed)
        acc.append(accuracy_table(X, boot, dataset))
        if roles.get(dataset) != "harness_check":
            from .analyze import Contrasts
            rank.append(ranking_table(Contrasts(X, boot), dataset))
            if X.columns.get_level_values(0).nunique() >= 2:
                con.append(contrasts(X, boot, dataset))
    tables = {
        "accuracies": pd.concat(acc, ignore_index=True),
        "rankings": pd.concat(rank, ignore_index=True) if rank else pd.DataFrame(),
        "contrasts": pd.concat(con, ignore_index=True) if con else pd.DataFrame(),
        "flips": flip_table(pred),
        "tokenization": tokenization_table(raw),
        "predictions": pred,
    }
    primary_names = [n for n, r in roles.items() if r == "primary"]
    c = tables["contrasts"]
    primary = c[c["dataset"].isin(primary_names)] if len(c) else c
    tables["hypotheses"] = hypothesis_summary(primary) if len(primary) else pd.DataFrame()
    reps = [replication(primary, c[c["dataset"] == n]) for n, r in roles.items() if r == "replication" and len(c)]
    tables["replication"] = pd.concat(reps, ignore_index=True) if reps else pd.DataFrame()
    official = cfg.get("official", {}).get("arc_c_tr", {})
    harness = [n for n, r in roles.items() if r == "harness_check"]
    h = tables["accuracies"][tables["accuracies"]["dataset"].isin(harness)].copy()
    if len(h):
        h["official"] = h["model"].map(official)
        h["difference"] = h["accuracy"] - h["official"]
    tables["harness_check"] = h
    summary = {row["hypothesis"]: bool(row["supported"]) for _, row in tables["hypotheses"].iterrows()} \
        if len(tables["hypotheses"]) else {}
    return summary, tables


def report(summary: dict, tables: dict[str, pd.DataFrame]) -> str:
    acc = tables["accuracies"]
    wide = acc.pivot_table(index=["dataset", "lang", "model"], columns="rule", values="accuracy").reset_index()
    c = tables["contrasts"]
    keep = ["dataset", "family", "lang", "model_a", "model_b", "choice", "estimate", "ci_low", "ci_high",
            "p_holm", "verdict"]
    parts = [
        "# Main study report\n",
        "Verdicts follow docs/main_protocol.md: meaningful = |I| >= 3 points and Holm p < 0.05; "
        "equivalent = 90% interval inside +/- 2 points.\n",
        "## Hypotheses (primary dataset)\n", md_table(tables["hypotheses"]),
        "```\n" + json.dumps(summary, indent=1) + "\n```\n",
        "## Contrasts (points)\n", md_table(c[keep] if len(c) else c),
        "## Replication of meaningful primary contrasts\n", md_table(tables["replication"]),
        "## Accuracy by rule (%)\n", md_table(wide),
        "## Rankings\n", md_table(tables["rankings"]),
        "## Prediction changes relative to the sum rule (% of items)\n", md_table(tables["flips"]),
        "## Tokenization\n", md_table(tables["tokenization"], "{:.3f}"),
        "## Harness check (exploratory)\n", md_table(tables["harness_check"]),
    ]
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, default=None)
    args = ap.parse_args()
    root = args.config.resolve().parent.parent
    cfg = load_config(args.config)
    raw_dir = args.raw_dir or root / cfg["run"]["output_dir"] / "raw"
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files in {raw_dir}")
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    summary, tables = analyze(raw, cfg)
    out = raw_dir.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if name == "predictions":
            df.to_parquet(out / "predictions.parquet", index=False)
        else:
            df.to_csv(out / f"{name}.csv", index=False)
    (out / "hypotheses.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "report.md").write_text(report(summary, tables), encoding="utf-8")
    print(f"hypotheses: {summary}  ->  {out / 'report.md'}")


if __name__ == "__main__":
    main()
