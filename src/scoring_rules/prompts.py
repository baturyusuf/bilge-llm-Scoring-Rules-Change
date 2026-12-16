"""Prompt templates.

``native-v1``: the prompt labels are written in the language of the item (Turkish items get
Turkish labels). Two formulations are produced from the same item:

* cloze (``cf``): the context ends with the answer label and every option is scored as a
  continuation " <option text>";
* multiple-choice (``mcf``): the options are listed with letters and the letters " A", " B", ...
  are scored as continuations.

The unconditional context used for PMI is the bare answer label ("Cevap:" / "Answer:").
"""

from __future__ import annotations

from .data import MCItem

TEMPLATE_VERSION = "native-v1"
LETTERS = "ABCDEFGH"

LABELS = {
    "tr": {"passage": "Metin:", "question": "Soru:", "answer": "Cevap:"},
    "en": {"passage": "Passage:", "question": "Question:", "answer": "Answer:"},
}


def _head(item: MCItem) -> list[str]:
    lab = LABELS[item.lang]
    lines = []
    if item.passage:
        lines.append(f"{lab['passage']} {item.passage}")
    lines.append(f"{lab['question']} {item.question}")
    return lines


def cloze_context(item: MCItem) -> str:
    return "\n".join(_head(item) + [LABELS[item.lang]["answer"]])


def mcf_context(item: MCItem) -> str:
    if len(item.options) > len(LETTERS):
        raise ValueError(f"too many options for letters: {item.item_id}")
    lines = _head(item) + [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(item.options)]
    return "\n".join(lines + [LABELS[item.lang]["answer"]])


def unconditional_context(lang: str) -> str:
    return LABELS[lang]["answer"]


def continuation(text: str) -> str:
    """Continuations start with one space, as in lm-evaluation-harness."""
    return " " + text.strip()


def solved_example(item: MCItem, formulation: str) -> str:
    """A demonstration: the prompt followed by its correct answer."""
    if formulation == "cf":
        return cloze_context(item) + continuation(item.options[item.gold])
    if formulation == "mcf":
        return mcf_context(item) + continuation(LETTERS[item.gold])
    raise ValueError(f"unknown formulation: {formulation}")


def requests_for(item: MCItem, formulation: str, shots: list[MCItem] | None = None) -> tuple[str, list[str], list[str]]:
    """Return (context, continuations, option texts the rules normalise by).

    ``shots`` are solved demonstrations placed before the item, separated by blank lines."""
    prefix = "".join(solved_example(s, formulation) + "\n\n" for s in (shots or []))
    if formulation == "cf":
        return prefix + cloze_context(item), [continuation(o) for o in item.options], list(item.options)
    if formulation == "mcf":
        letters = [LETTERS[i] for i in range(len(item.options))]
        return prefix + mcf_context(item), [continuation(x) for x in letters], letters
    raise ValueError(f"unknown formulation: {formulation}")
