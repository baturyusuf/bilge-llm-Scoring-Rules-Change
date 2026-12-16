"""Pilot analysis and the pre-registered go/no-go decision (docs/pilot_protocol.md).

    python -m scoring_rules.analyze --config configs/pilot.toml

All uncertainty comes from one cluster bootstrap per dataset: passages (Belebele) or items
(ARC) are resampled with replacement, and the same resampled clusters are used for every
model, language and rule, so all contrasts are paired.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .rules import CF_RULES, predictions
from .run import load_config

GO_POINTS = 3.0          # minimum effect, in accuracy points, that counts towards GO
EQUIVALENCE_MARGIN = 2.0  # +/- points for the equivalence (reframe) outcome
ALPHA = 0.05


# ---------------------------------------------------------------- bootstrap

def correctness_matrix(pred: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, pd.Series]:
    sub = pred[pred["dataset"] == dataset]
    X = sub.pivot_table(index="item_id", columns=["model", "lang", "rule"], values="correct", aggfunc="first")
    if X.isna().any().any():
        raise ValueError(f"{dataset}: conditions are not scored on the same items")
    clusters = sub.drop_duplicates("item_id").set_index("item_id")["cluster_id"].reindex(X.index)
    return X, clusters


def cluster_bootstrap(X: pd.DataFrame, clusters: pd.Series, replicates: int, seed: int) -> np.ndarray:
    """(replicates x conditions) matrix of bootstrap accuracies."""
    codes, uniques = pd.factorize(clusters)
    k = len(uniques)
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, codes, X.to_numpy(dtype=float))
    sizes = np.bincount(codes, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty((replicates, X.shape[1]))
    step = max(1, min(replicates, 2_000_000 // max(k, 1)))  # bounded memory for large item sets
    for start in range(0, replicates, step):
        n = min(step, replicates - start)
        weights = rng.multinomial(k, np.full(k, 1.0 / k), size=n).astype(float)
        out[start : start + n] = (weights @ sums) / (weights @ sizes)[:, None]
    return out


def describe(point: float, boot: np.ndarray, level: float = 0.95) -> dict:
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    lo90, hi90 = np.quantile(boot, [0.05, 0.95])
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return {"estimate": 100 * point, "ci_low": 100 * lo, "ci_high": 100 * hi,
            "ci90_low": 100 * lo90, "ci90_high": 100 * hi90, "p": p}


def holm(pvalues: pd.Series) -> pd.Series:
    order = np.argsort(pvalues.to_numpy())
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues.iloc[idx])
        adjusted[idx] = min(1.0, running)
    return pd.Series(adjusted, index=pvalues.index)


# ---------------------------------------------------------------- statistics

class Contrasts:
    def __init__(self, X: pd.DataFrame, boot: np.ndarray):
        self.cols = {c: i for i, c in enumerate(X.columns)}
        self.point = X.mean().to_numpy()
        self.boot = boot
        self.models = sorted({c[0] for c in X.columns})
        self.langs = sorted({c[1] for c in X.columns})
        self.rules = [r for r in CF_RULES if any(c[2] == r for c in X.columns)]

    def acc(self, model: str, lang: str, rule: str) -> tuple[float, np.ndarray]:
        i = self.cols[(model, lang, rule)]
        return self.point[i], self.boot[:, i]


def accuracy_table(X: pd.DataFrame, boot: np.ndarray, dataset: str) -> pd.DataFrame:
    rows = []
    for i, (model, lang, rule) in enumerate(X.columns):
        d = describe(X.iloc[:, i].mean(), boot[:, i])
        rows.append({"dataset": dataset, "model": model, "lang": lang, "rule": rule, "n_items": len(X),
                     "accuracy": d["estimate"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]})
    return pd.DataFrame(rows)


def interaction_table(c: Contrasts, dataset: str) -> pd.DataFrame:
    """(acc_a - acc_b | rule r) - (acc_a - acc_b | rule s): does the rule change the gap between models?"""
    rows = []
    for lang in c.langs:
        for ma, mb in itertools.combinations(c.models, 2):
            for r, s in itertools.combinations(c.rules, 2):
                pa_r, ba_r = c.acc(ma, lang, r)
                pb_r, bb_r = c.acc(mb, lang, r)
                pa_s, ba_s = c.acc(ma, lang, s)
                pb_s, bb_s = c.acc(mb, lang, s)
                d = describe((pa_r - pb_r) - (pa_s - pb_s), (ba_r - bb_r) - (ba_s - bb_s))
                rows.append({"dataset": dataset, "lang": lang, "model_a": ma, "model_b": mb,
                             "rule_r": r, "rule_s": s, **d})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby("lang", group_keys=False)["p"].apply(holm)
    return out


def spread_table(c: Contrasts, dataset: str) -> pd.DataFrame:
    """Rule spread (max - min accuracy over cloze rules) per model and language, and TR - EN."""
    rows, spreads = [], {}
    for model in c.models:
        for lang in c.langs:
            pts = np.array([c.acc(model, lang, r)[0] for r in c.rules])
            bts = np.stack([c.acc(model, lang, r)[1] for r in c.rules], axis=1)
            spreads[(model, lang)] = (pts.max() - pts.min(), bts.max(axis=1) - bts.min(axis=1))
            d = describe(*spreads[(model, lang)])
            d["p"] = np.nan  # a spread is non-negative by construction; no test against zero
            rows.append({"dataset": dataset, "model": model, "contrast": f"spread_{lang}",
                         "best_rule": c.rules[int(pts.argmax())], "worst_rule": c.rules[int(pts.argmin())], **d})
        if {"tr", "en"} <= set(c.langs):
            (ptr, btr), (pen, ben) = spreads[(model, "tr")], spreads[(model, "en")]
            rows.append({"dataset": dataset, "model": model, "contrast": "spread_tr_minus_en",
                         **describe(ptr - pen, btr - ben)})
    out = pd.DataFrame(rows)
    mask = out["contrast"] == "spread_tr_minus_en"
    if mask.any():
        out.loc[mask, "p_holm"] = holm(out.loc[mask, "p"]).to_numpy()
    return out


def ranking_table(c: Contrasts, dataset: str) -> pd.DataFrame:
    rows = []
    for lang in c.langs:
        for rule in c.rules + (["mcf"] if any(k[2] == "mcf" for k in c.cols) else []):
            accs = {m: c.acc(m, lang, rule) for m in c.models}
            order = sorted(c.models, key=lambda m: -accs[m][0])
            boot_top = np.stack([accs[m][1] for m in c.models], axis=1).argmax(axis=1)
            p_top = {m: float((boot_top == i).mean()) for i, m in enumerate(c.models)}
            rows.append({"dataset": dataset, "lang": lang, "rule": rule, "ranking": " > ".join(order),
                         "p_first": ", ".join(f"{m} {p_top[m]:.2f}" for m in order)})
    return pd.DataFrame(rows)


def flip_table(pred: pd.DataFrame) -> pd.DataFrame:
    wide = pred.pivot_table(index=["dataset", "model", "lang", "item_id"], columns="rule", values="pred", aggfunc="first")
    rows = []
    for (dataset, model, lang), g in wide.groupby(level=[0, 1, 2]):
        row = {"dataset": dataset, "model": model, "lang": lang}
        for rule in [r for r in CF_RULES if r != "sum" and r in g.columns] + (["mcf"] if "mcf" in g.columns else []):
            row[f"flip_vs_sum_{rule}"] = 100 * float((g[rule] != g["sum"]).mean())
        row["any_cf_disagreement"] = 100 * float(g[[r for r in CF_RULES if r in g.columns]].nunique(axis=1).gt(1).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def tokenization_table(raw: pd.DataFrame) -> pd.DataFrame:
    cf = raw[raw["formulation"] == "cf"]
    g = cf.groupby(["dataset", "model", "lang"])
    return pd.DataFrame({
        "tokens_per_word": g["n_tokens"].sum() / g["n_words"].sum(),
        "tokens_per_char": g["n_tokens"].sum() / g["n_chars"].sum(),
        "bytes_per_char": g["n_bytes"].sum() / g["n_chars"].sum(),
        "boundary_mismatch_pct": 100 * g["boundary_mismatch"].mean(),
    }).reset_index()


def harness_check(acc: pd.DataFrame, official: dict) -> pd.DataFrame:
    rows = []
    sub = acc[(acc["dataset"] == "arc_c") & (acc["lang"] == "tr")]
    for model, target in official.items():
        m = sub[sub["model"] == model]
        if m.empty:
            continue
        for _, r in m.iterrows():
            rows.append({"model": model, "rule": r["rule"], "accuracy": r["accuracy"], "official": target,
                         "difference": r["accuracy"] - target})
    out = pd.DataFrame(rows)
    if len(out):
        out["within_2_points"] = out["difference"].abs() <= 2.0
    return out


# ---------------------------------------------------------------- decision

def decide(inter: pd.DataFrame, spreads: pd.DataFrame) -> dict:
    tr = inter[inter["lang"] == "tr"]
    en = inter[inter["lang"] == "en"]
    hit = lambda df: df[(df["estimate"].abs() >= GO_POINTS) & (df["p_holm"] < ALPHA)]
    crit_a, crit_a_en = hit(tr), hit(en)
    lang_rows = spreads[spreads["contrast"] == "spread_tr_minus_en"]
    crit_b = hit(lang_rows) if "p_holm" in lang_rows else lang_rows.iloc[0:0]
    if len(crit_a) or len(crit_b):
        outcome = "GO"
    elif len(tr) and ((tr["ci90_low"] > -EQUIVALENCE_MARGIN) & (tr["ci90_high"] < EQUIVALENCE_MARGIN)).all():
        outcome = "EQUIVALENCE"
    else:
        outcome = "INCONCLUSIVE"
    return {
        "outcome": outcome,
        "criterion_a_tr_interactions": len(crit_a),
        "criterion_a_en_interactions": len(crit_a_en),
        "criterion_b_language_spread": len(crit_b),
        "turkish_specific": bool(len(crit_b)) or (bool(len(crit_a)) and not len(crit_a_en)),
        "go_points": GO_POINTS, "equivalence_margin": EQUIVALENCE_MARGIN, "alpha": ALPHA,
    }


# ---------------------------------------------------------------- report

def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    if df.empty:
        return "_(no rows)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def report(decision: dict, tables: dict[str, pd.DataFrame]) -> str:
    acc = tables["accuracies"]
    wide = acc.pivot_table(index=["dataset", "lang", "model"], columns="rule", values="accuracy").reset_index()
    inter = tables["interactions"]
    top = inter.reindex(inter["estimate"].abs().sort_values(ascending=False).index).head(15) if len(inter) else inter
    keep = ["dataset", "lang", "model_a", "model_b", "rule_r", "rule_s", "estimate", "ci_low", "ci_high", "p_holm"]
    parts = [
        "# Pilot report\n",
        f"**Decision: {decision['outcome']}**  (Turkish-specific evidence: {decision['turkish_specific']})\n",
        "```\n" + json.dumps(decision, indent=1) + "\n```\n",
        "## Accuracy by rule (%)\n", md_table(wide),
        "## Largest rule x model interactions (points)\n",
        "Change in the accuracy gap between two models when rule r replaces rule s; Holm-adjusted within language.\n\n",
        md_table(top[keep] if len(top) else top),
        "## Rule spread and Turkish - English contrast (points)\n",
        md_table(tables["spreads"].drop(columns=["ci90_low", "ci90_high"], errors="ignore")),
        "## Rankings\n", md_table(tables["rankings"]),
        "## Prediction changes relative to the sum rule (% of items)\n", md_table(tables["flips"]),
        "## Tokenization\n", md_table(tables["tokenization"], "{:.3f}"),
        "## Harness check: ARC-Challenge-TR vs model card (developer-reported)\n", md_table(tables["harness_check"]),
    ]
    return "\n".join(parts)


def analyze(raw: pd.DataFrame, cfg: dict, decision_datasets: list[str]) -> tuple[dict, dict[str, pd.DataFrame]]:
    seed = cfg["run"]["seed"]
    replicates = cfg["run"].get("bootstrap_replicates", 5000)
    pred = predictions(raw)
    tables: dict[str, list[pd.DataFrame]] = {k: [] for k in ["accuracies", "interactions", "spreads", "rankings"]}
    for dataset in sorted(pred["dataset"].unique()):
        X, clusters = correctness_matrix(pred, dataset)
        boot = cluster_bootstrap(X, clusters, replicates, seed)
        c = Contrasts(X, boot)
        tables["accuracies"].append(accuracy_table(X, boot, dataset))
        tables["rankings"].append(ranking_table(c, dataset))
        if len(c.models) >= 2:
            tables["interactions"].append(interaction_table(c, dataset))
        tables["spreads"].append(spread_table(c, dataset))
    out = {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in tables.items()}
    out["flips"] = flip_table(pred)
    out["tokenization"] = tokenization_table(raw)
    out["harness_check"] = harness_check(out["accuracies"], cfg.get("official", {}).get("arc_c_tr", {}))
    out["predictions"] = pred
    inter, spreads = out["interactions"], out["spreads"]
    if len(inter):
        inter = inter[inter["dataset"].isin(decision_datasets)]
    spreads = spreads[spreads["dataset"].isin(decision_datasets)] if len(spreads) else spreads
    decision = decide(inter, spreads) if len(inter) else {"outcome": "NOT ENOUGH MODELS"}
    return decision, out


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
    decision_datasets = [t["dataset"] for t in cfg["tasks"] if t.get("role") == "decision"]
    decision, tables = analyze(raw, cfg, decision_datasets)
    out = raw_dir.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if name == "predictions":
            df.to_parquet(out / "predictions.parquet", index=False)
        else:
            df.to_csv(out / f"{name}.csv", index=False)
    (out / "decision.json").write_text(json.dumps(decision, indent=1), encoding="utf-8")
    (out / "report.md").write_text(report(decision, tables), encoding="utf-8")
    print(f"decision: {decision['outcome']}  ->  {out / 'report.md'}")


if __name__ == "__main__":
    main()
