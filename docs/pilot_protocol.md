# Pilot protocol: do scoring rules change which language model wins?

Status: written 2026-12-15, before any of the pilot models was scored. The commit that adds this
file is the pre-registration of the pilot; every later change is logged in `docs/deviations.md`.

## 1. Purpose

The pilot decides whether the main study (Paper 1) goes ahead as designed. It also checks that the
harness reproduces developer-reported numbers. It does not test the paper's confirmatory
hypotheses: those will be fixed in a separate protocol, using data the pilot never touches.

Questions the main study will ask:

- **RQ1.** Does the choice of likelihood scoring rule change the accuracy gap between models, and
  with it the ranking?
- **RQ2.** Is that effect larger in Turkish than in English on the same (parallel) items?
- **RQ3.** Do item-level properties (option length in tokens, characters, bytes and words; share of
  multi-byte Turkish letters) explain which items change prediction between rules?

The pilot only estimates RQ1 and RQ2 effect sizes; RQ3 is left to the main study.

## 2. Models

All in BF16, loaded with `transformers>=5` at the revisions below. Gemma 2 uses eager attention
because SDPA does not apply its attention soft-capping.

| Key | Hub id | Revision |
|---|---|---|
| bilge-9b | BILGEM-AI/Bilge-9B-base | 80a1afcddd45b33cebad7924d3233316d33dde88 |
| gemma2-9b | google/gemma-2-9b | 33c193028431c2fde6c6e51f29e6f17b60cbfac6 |
| qwen3-8b | Qwen/Qwen3-8B-Base | 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 |

These are the three models with the highest average on the Bilge-9B-base model card (59.29, 58.91
and 58.45: a 0.84-point spread). Bilge-9B-base and Qwen3-8B-Base share the `Qwen3ForCausalLM`
architecture but differ in tokenizer and training data.

## 3. Data

**Decision data: Belebele, Turkish and English** (`facebook/belebele`, revision
`c8e56b6fb6e58e7000e648ffb8828375ac7c059b`, files `tur_Latn.jsonl` and `eng_Latn.jsonl`,
CC BY-SA 4.0). The two languages contain the same 900 questions with the same answer key
(checked by `scripts/make_split.py`).

Questions that share a passage are correlated, so the split is by passage source link: 488
passages were shuffled with seed 20261215 and one third was assigned to the pilot.

| Subset | Passages | Questions per language |
|---|---|---|
| pilot | 163 | 306 |
| held out (main study only) | 325 | 594 |

The assignment is in `splits/belebele_passage_split.json`
(sha256 `e13e37745e1efdc60cea12da5fac66e5842b2364f37f8cf850701e37f7989449` of the file as stored in
the repository, with LF line endings).

**Harness check: ARC-Challenge test set, Turkish and English** (`BILGEM-AI/ARC-Challenge-TR`,
revision `c861177dbfa6cdd98a84e8d3c5d9a4c939e0ed33`, CC BY-SA 4.0, 1,172 items). The file keeps
the English original next to an LLM-produced Turkish translation. It is released by the
developer of one of the models, so it is reported separately and never used for a decision.

**Not touched by the pilot:** the Belebele held-out passages, TurkishMMLU (public 900-question
test set), Global-MMLU (Turkish and English) and the other developer-released Turkish sets.

## 4. Prompts and formulations

Template `native-v1`: labels in the item's language. Turkish shown; English uses
`Passage:` / `Question:` / `Answer:`.

Cloze (`cf`): every option is scored as the continuation `" " + option`.

```
Metin: {passage}
Soru: {question}
Cevap:
```

Multiple choice (`mcf`): the options are listed, and the continuations `" A"`, `" B"`, ... are scored.

```
Metin: {passage}
Soru: {question}
A. {option 1}
B. {option 2}
C. {option 3}
D. {option 4}
Cevap:
```

Unconditional context for PMI: `Cevap:` / `Answer:`. ARC items have no passage line. Zero-shot only.

## 5. Scoring rules

For option *o* with continuation log-likelihood *L(o)*:

| Rule | Score |
|---|---|
| sum | L(o) |
| token | L(o) / number of continuation tokens |
| char | L(o) / number of Unicode characters of the option text |
| byte | L(o) / number of UTF-8 bytes of the option text |
| word | L(o) / number of whitespace-separated words |
| pmi | L(o) − log p(o \| unconditional context) |
| mcf | log-probability of the option's letter in the multiple-choice prompt |

The prediction is the option with the highest score (first option on exact ties). The six cloze
rules form the decision family; `mcf` is reported but not part of any decision.

Tokenisation follows lm-evaluation-harness (`context + continuation` tokenised as a whole; the
continuation is everything after the context's token count). All options of one item are scored in
one right-padded batch. Per-token log-probabilities are stored, so every rule is computed from the
same forward passes.

## 6. Statistics

- Cluster bootstrap: 5,000 replicates, seed 20261215. Clusters are passages for Belebele and items
  for ARC. The same resampled clusters are used for every model, language and rule, so all
  contrasts are paired.
- Accuracy per model × language × rule, with 95% percentile intervals.
- **Rule × model interaction**: for models *a*, *b* and rules *r*, *s* in one language,
  I = (acc_a,r − acc_b,r) − (acc_a,s − acc_b,s): how much changing the rule changes the gap
  between two models. 3 model pairs × 15 rule pairs = 45 contrasts per language. Two-sided
  bootstrap p-values, Holm-adjusted within each language.
- **Rule spread** of a model in a language: the highest minus the lowest accuracy over the six
  cloze rules. **Language contrast** per model: spread(TR) − spread(EN), Holm-adjusted over the
  three models.
- Descriptive: rankings and the bootstrap probability of each model being first, the share of
  items whose prediction changes between rules, and tokens per word, tokens per character and
  bytes per character.

## 7. Decision rules

Thresholds are in accuracy points. 3 points is about 3.5 times the 0.84-point spread of the
three models on the model card.

| Outcome | Condition (Belebele pilot only) | Consequence |
|---|---|---|
| **GO** | (a) at least one Turkish interaction with \|I\| ≥ 3 and Holm p < 0.05, **or** (b) at least one model with \|spread(TR) − spread(EN)\| ≥ 3 and Holm p < 0.05 | Main study as designed |
| **EQUIVALENCE** | not GO, and the 90% interval of every Turkish interaction lies inside ±2 | Reframe Paper 1 around rank robustness (equivalence) and calibration |
| **INCONCLUSIVE** | neither | Run the main study's power analysis on the pilot variances before committing to a framing |

The result is also flagged **Turkish-specific** when (b) holds, or when (a) holds and no English
interaction meets the same bar. This flag supports, but is not required for, a Q1-oriented framing.

## 8. Harness check

For each model, ARC-Challenge-TR accuracy under every rule is compared with the model-card value
(Bilge 54.35, gemma-2-9b 57.00, Qwen3-8B-Base 52.90). The developer has not disclosed its
evaluation settings, so a miss does not stop the pilot. If no rule comes within 2 points for any
model, the harness is investigated (shots, prompt, normalisation) before the main study, and the
developer's settings are requested.

## 9. Deferred to the main study

Bayesian accuracy (Oostermeijer, ICML 2026, PMLR 306), few-shot prompts, template variants
(including English labels on Turkish items), more models, Global-MMLU and TurkishMMLU, and the
item-level mixed models for RQ3.
