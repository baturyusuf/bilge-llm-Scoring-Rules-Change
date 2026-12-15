import json
from pathlib import Path

import pytest

from scoring_rules.data import parse_arc_tr, parse_belebele, passage_split, select_subset
from scoring_rules.prompts import cloze_context, continuation, mcf_context, requests_for

ROOT = Path(__file__).resolve().parents[1]


def _belebele_record(link, qn, answer):
    return {"link": link, "question_number": qn, "flores_passage": "Kısa bir metin.", "question": "Hangisi?",
            "mc_answer1": "bir", "mc_answer2": "iki", "mc_answer3": "üç", "mc_answer4": "dört",
            "correct_answer_num": str(answer)}


def test_belebele_ids_are_shared_across_languages():
    recs = [_belebele_record("https://x/a", 1, 3), _belebele_record("https://x/a", 2, 1)]
    tr, en = parse_belebele(recs, "tr"), parse_belebele(recs, "en")
    assert [i.item_id for i in tr] == [i.item_id for i in en]
    assert tr[0].gold == 2 and tr[1].gold == 0
    assert tr[0].cluster_id == tr[1].cluster_id == "https://x/a"


def test_arc_numeric_labels_and_languages():
    rec = {"id": "Q1", "question": "Which?", "choices": {"text": ["a", "b", "c", "d"], "label": ["1", "2", "3", "4"]},
           "answerKey": "3", "question translated": "Hangisi?",
           "choices translated": {"text": ["a", "b", "c", "ç"], "label": ["1", "2", "3", "4"]}}
    (tr,), (en,) = parse_arc_tr([rec], "tr"), parse_arc_tr([rec], "en")
    assert tr.gold == en.gold == 2
    assert tr.question == "Hangisi?" and en.question == "Which?"
    assert tr.options[-1] == "ç"


def test_passage_split_is_deterministic_and_complete():
    clusters = [f"c{i}" for i in range(30)] * 2
    a = passage_split(clusters, seed=7)
    assert a == passage_split(clusters, seed=7)
    assert set(a) == set(clusters)
    assert sum(v == "pilot" for v in a.values()) == 10


def test_select_subset_needs_every_cluster():
    recs = [_belebele_record("https://x/a", 1, 1), _belebele_record("https://x/b", 1, 1)]
    items = parse_belebele(recs, "tr")
    assert len(select_subset(items, "pilot", {"https://x/a": "pilot", "https://x/b": "heldout"})) == 1
    with pytest.raises(ValueError):
        select_subset(items, "pilot", {"https://x/a": "pilot"})


def test_committed_split_file_is_consistent():
    payload = json.loads((ROOT / "splits" / "belebele_passage_split.json").read_text(encoding="utf-8"))
    values = list(payload["assignment"].values())
    assert set(values) == {"pilot", "heldout"}
    assert payload["clusters"] == {"heldout": values.count("heldout"), "pilot": values.count("pilot")}
    assert sum(payload["items_per_language"].values()) == 900


def test_prompts():
    item = parse_belebele([_belebele_record("https://x/a", 1, 1)], "tr")[0]
    ctx = cloze_context(item)
    assert ctx.startswith("Metin: Kısa bir metin.\nSoru: Hangisi?") and ctx.endswith("\nCevap:")
    assert "\nC. üç\n" in mcf_context(item)
    assert continuation(" üç ") == " üç"
    _, conts, texts = requests_for(item, "mcf")
    assert conts == [" A", " B", " C", " D"] and texts == ["A", "B", "C", "D"]
