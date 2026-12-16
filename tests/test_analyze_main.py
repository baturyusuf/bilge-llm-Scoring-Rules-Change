import numpy as np
import pandas as pd

from scoring_rules.analyze import cluster_bootstrap, correctness_matrix
from scoring_rules.analyze_main import contrasts, hypothesis_summary, replication
from scoring_rules.rules import ALL_RULES


def _predictions(n=1500, seed=0, mcf_boost_tr=True, token_boost_tr=True):
    """Models A and B are equally accurate under every choice, except in Turkish: A gains under the
    letter formulation (mcf) and B gains under the token rule."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        base = {m: rng.random() < 0.6 for m in "AB"}
        boost = rng.random() < 0.3
        for lang in ("tr", "en"):
            for rule in ALL_RULES:
                for m in "AB":
                    ok = base[m]
                    if lang == "tr" and mcf_boost_tr and rule == "mcf" and m == "A":
                        ok = ok or boost
                    if lang == "tr" and token_boost_tr and rule == "token" and m == "B":
                        ok = ok or boost
                    rows.append({"model": m, "dataset": "d", "lang": lang, "item_id": f"q{i}",
                                 "cluster_id": f"q{i}", "rule": rule, "correct": int(ok)})
    return pd.DataFrame(rows)


def _contrasts(pred):
    X, clusters = correctness_matrix(pred, "d")
    return contrasts(X, cluster_bootstrap(X, clusters, 2000, 1), "d")


def test_families_and_verdicts():
    c = _contrasts(_predictions())
    assert set(c["family"]) == {"H1_tr", "H1_en", "H2_tr", "H2_en", "H3a", "H3b"}
    get = lambda fam, choice: c[(c.family == fam) & (c.choice == choice)].iloc[0]
    assert get("H1_tr", "mcf")["verdict"] == "meaningful" and get("H1_tr", "mcf")["estimate"] > 0
    assert get("H1_en", "mcf")["verdict"] == "equivalent"
    assert get("H3a", "mcf")["verdict"] == "meaningful"
    assert get("H2_tr", "token")["verdict"] == "meaningful" and get("H2_tr", "token")["estimate"] < 0
    assert get("H2_tr", "pmi")["verdict"] == "equivalent"
    assert get("H3b", "token")["verdict"] == "meaningful"
    s = hypothesis_summary(c).set_index("hypothesis")["supported"].to_dict()
    assert s == {"H1_en": False, "H1_tr": True, "H2_en": False, "H2_tr": True, "H3a": True, "H3b": True}


def test_no_effect_supports_nothing():
    c = _contrasts(_predictions(mcf_boost_tr=False, token_boost_tr=False))
    assert not hypothesis_summary(c)["supported"].any()
    assert (c["verdict"] == "equivalent").mean() > 0.9


def test_replication_checks_direction():
    primary = _contrasts(_predictions(seed=0))
    secondary = _contrasts(_predictions(seed=1)).assign(dataset="other")
    rep = replication(primary, secondary)
    assert len(rep) == int((primary["verdict"] == "meaningful").sum())
    assert rep["same_direction"].all()
