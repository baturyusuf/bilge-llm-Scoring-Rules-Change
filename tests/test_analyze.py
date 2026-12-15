import numpy as np
import pandas as pd
import pytest

from scoring_rules.analyze import (Contrasts, cluster_bootstrap, correctness_matrix, decide, holm,
                                   interaction_table, spread_table)
from scoring_rules.rules import CF_RULES


def test_holm_matches_hand_computation():
    adjusted = holm(pd.Series([0.01, 0.04, 0.03]))
    assert adjusted.tolist() == pytest.approx([0.03, 0.06, 0.06])


def _predictions(effect_tr: bool, n_clusters: int = 120, per_cluster: int = 2, seed: int = 0) -> pd.DataFrame:
    """Two models with equal accuracy under every rule, except that in Turkish model A gains
    25 points under the token rule when ``effect_tr`` is true."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_clusters):
        for q in range(per_cluster):
            item = f"c{c}-q{q}"
            base = {m: rng.random() < 0.6 for m in ("A", "B")}
            boost = rng.random() < 0.25
            for lang in ("tr", "en"):
                for rule in CF_RULES:
                    for model in ("A", "B"):
                        correct = base[model]
                        if effect_tr and lang == "tr" and rule == "token" and model == "A":
                            correct = correct or boost
                        rows.append({"model": model, "dataset": "d", "lang": lang, "item_id": item,
                                     "cluster_id": f"c{c}", "rule": rule, "correct": int(correct)})
    return pd.DataFrame(rows)


def _decision(pred):
    X, clusters = correctness_matrix(pred, "d")
    boot = cluster_bootstrap(X, clusters, replicates=2000, seed=1)
    c = Contrasts(X, boot)
    return decide(interaction_table(c, "d"), spread_table(c, "d"))


def test_a_turkish_only_rule_effect_gives_go():
    result = _decision(_predictions(effect_tr=True))
    assert result["outcome"] == "GO"
    assert result["criterion_a_tr_interactions"] > 0
    assert result["criterion_a_en_interactions"] == 0
    assert result["turkish_specific"]


def test_identical_rules_give_equivalence():
    result = _decision(_predictions(effect_tr=False))
    assert result["outcome"] == "EQUIVALENCE"


def test_bootstrap_is_reproducible():
    X, clusters = correctness_matrix(_predictions(effect_tr=True, n_clusters=10), "d")
    a = cluster_bootstrap(X, clusters, replicates=50, seed=3)
    b = cluster_bootstrap(X, clusters, replicates=50, seed=3)
    assert np.array_equal(a, b)
