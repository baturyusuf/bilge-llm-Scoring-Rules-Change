import pandas as pd
import pytest

from scoring_rules.rules import ALL_RULES, predictions, text_lengths


def _row(form, idx, text, sum_lp, n_tokens):
    return {"model": "m", "dataset": "d", "lang": "tr", "item_id": "q1", "cluster_id": "c1", "gold": 0,
            "formulation": form, "option_idx": idx, "n_options": 2, "option_text": text, "sum_logprob": sum_lp,
            "n_tokens": n_tokens, **text_lengths(text)}


def _raw():
    # "ağaç" has 4 characters and 6 UTF-8 bytes; "agac" has 4 of each.
    return pd.DataFrame([
        _row("cf", 0, "ağaç", -6.0, 2),
        _row("cf", 1, "agac", -5.0, 4),
        _row("uncond", 0, "ağaç", -10.0, 2),
        _row("uncond", 1, "agac", -5.0, 4),
        _row("mcf", 0, "A", -0.5, 1),
        _row("mcf", 1, "B", -2.0, 1),
    ])


def test_each_rule_picks_the_expected_option():
    pred = predictions(_raw()).set_index("rule")["pred"].to_dict()
    assert set(pred) == set(ALL_RULES)
    # sum: -6 vs -5; token: -3 vs -1.25; char: -1.5 vs -1.25; word: one word each -> same as sum
    assert pred["sum"] == 1 and pred["token"] == 1 and pred["char"] == 1 and pred["word"] == 1
    # byte: -6/6 = -1.0 beats -5/4 = -1.25, so the Turkish spelling wins only under bytes
    assert pred["byte"] == 0
    # pmi: -6 - (-10) = 4 beats -5 - (-5) = 0
    assert pred["pmi"] == 0
    assert pred["mcf"] == 0


def test_correctness_follows_gold():
    out = predictions(_raw())
    assert (out["correct"] == (out["pred"] == out["gold"]).astype(int)).all()


def test_text_lengths_count_turkish_letters_as_two_bytes():
    text = "İstanbul'da ağaç"
    lengths = text_lengths(text)
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    assert non_ascii == 3
    assert lengths["n_bytes"] - lengths["n_chars"] == non_ascii
    assert lengths["n_words"] == 2


def test_missing_option_is_rejected():
    raw = _raw()
    raw = raw.drop(raw[(raw["formulation"] == "cf") & (raw["option_idx"] == 1)].index)
    with pytest.raises(ValueError):
        predictions(raw)


def test_missing_unconditional_score_is_rejected():
    raw = _raw()
    raw = raw.drop(raw[raw["formulation"] == "uncond"].index[:1])
    with pytest.raises(ValueError):
        predictions(raw)
