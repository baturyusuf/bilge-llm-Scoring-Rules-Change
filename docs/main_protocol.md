# Main study protocol (confirmatory)

Status: written 2026-12-16, after the pilot and before any main-study item was scored. The commit
that adds this file, `configs/main.toml` and `src/scoring_rules/analyze_main.py` is the
pre-registration of the main study. Every later change is logged in `docs/deviations.md`.

## 1. What the pilot showed

The pilot (`docs/pilot_protocol.md`; Belebele pilot passages, three models, run on a Colab A100)
ended **INCONCLUSIVE** under its pre-registered rules: no Turkish rule × model interaction reached
3 points with Holm p < 0.05, while 7 English ones did (all PMI against another rule), and no
Turkish–English difference in rule sensitivity was significant. Its interaction standard errors
(about 2.8 points on 306 Belebele questions) were too large for the 3-point criterion.

Two patterns seen in the pilot motivate the hypotheses below: the letter (multiple-choice)
formulation reordered the models relative to cloze scoring, and PMI changed model gaps more than
the length normalisations did. Because these were seen in pilot data, they are tested here only
on data the pilot never touched.

## 2. Hypotheses

The reference cloze rule is **char** (log-likelihood per character), the normalisation used for
MMLU-style cloze tasks by lm-evaluation-harness (`acc_norm`) and OLMES. For models *a*, *b* and a
scoring choice *x*, a contrast is

    I = (acc_a,x − acc_b,x) − (acc_a,char − acc_b,char)

i.e. how much choosing *x* instead of the reference changes the gap between the two models.

| Hypothesis | Contrasts | Family size |
|---|---|---|
| **H1 (format, Turkish).** Switching from cloze (char) to the letter formulation changes the gap between at least one pair of models. | x = mcf, 3 model pairs | 3 |
| **H2 (scoring rule, Turkish).** Replacing char by sum, token, byte, word or PMI changes the gap between at least one pair of models. | 5 rules × 3 pairs | 15 |
| **H3a (language, format).** The H1 contrasts differ between Turkish and English on the same items: I_tr − I_en. | 3 | 3 |
| **H3b (language, rules).** The H2 contrasts differ between Turkish and English: I_tr − I_en. | 15 | 15 |
| H1_en, H2_en (secondary). The English counterparts of H1 and H2. | 3 and 15 | 3 and 15 |

All tests are two-sided. Direction seen in the pilot, for transparency only: Bilge-9B-base lost
relative standing under the letter formulation.

## 3. Data

| Role | Dataset | Items | Clusters |
|---|---|---|---|
| Primary | Global-MMLU test, Turkish and English (`CohereLabs/Global-MMLU` @ `0e619dbe…`, Apache 2.0) | all 14,042, paired by `sample_id`, identical answer keys | items |
| Replication | Belebele held-out passages (`facebook/belebele` @ `c8e56b6f…`, split file from the pilot) | 594 per language, paired | 325 passages |
| Replication | TurkishMMLU public test (`AYueksel/TurkishMMLU` @ `fcbe5bb1…`) | 897 (900 minus 3 whose options are only letters because the content is an image) | items |
| Exploratory | ARC-Challenge-TR 25-shot harness check | 300 sampled items (seed 20261216) | items |

The Turkish Global-MMLU text is machine translation with partial community post-editing; per-item
provenance is not available. TurkishMMLU is written natively in Turkish; its dataset card states
no licence, so it is used for evaluation only and its questions are not redistributed.

## 4. Models, prompts and computation

The three pilot models at the same revisions, in BF16, with Hub kernels off: Bilge-9B-base,
gemma-2-9b (eager attention), Qwen3-8B-Base. Prompts are the pilot's `native-v1` templates,
zero-shot, in both formulations (cloze and letter). The seven scoring choices are the pilot's six
cloze rules plus the letter formulation. All models run on the same machine (the local RTX 4060
Laptop GPU, 8 GB, with CPU offloading), so hardware does not differ between the models being
compared. The batching settings are recorded in each run's metadata.

## 5. Analysis

Implemented in `src/scoring_rules/analyze_main.py`.

- Cluster bootstrap, 10,000 replicates, seed 20261216, the same resampled clusters for every
  model, language and rule, so all contrasts are paired.
- Two-sided bootstrap p-values; Holm adjustment within each family in the table above.
- Verdict per contrast: **meaningful** if |I| ≥ 3 points and Holm p < 0.05; **equivalent** if the
  90% interval lies inside ±2 points; **small** if Holm p < 0.05 but |I| < 3 and not equivalent;
  otherwise **inconclusive**.
- A hypothesis is **supported** if at least one of its contrasts is meaningful. A hypothesis whose
  contrasts are all equivalent is reported as evidence of robustness.

## 6. Sample size

On the pilot's ARC-Challenge-TR data (1,172 independent items) the Turkish interaction standard
error was about 1.65 points. Scaling by the square root of the item count gives about 0.48 points
for 14,042 items, and about 0.7 points for the Turkish–English differences. 80% power for a
3-point effect after Holm correction over 15 tests needs about 0.79. The full Global-MMLU set is
used, instead of the 6,000 items this would need for H1/H2 alone, so that H3 also has adequate
power. These are approximations that assume variances similar to the pilot's.

## 7. Replication datasets

For every meaningful primary contrast, the same contrast is estimated on the Belebele held-out
passages (both languages) and on TurkishMMLU (Turkish), with 95% intervals and the share of
contrasts that point the same way. No new hypothesis tests are made on them.

## 8. Exploratory analyses

Reported separately and labelled exploratory: results on the culturally agnostic and culturally
sensitive Global-MMLU subsets; item-level predictors of prediction changes between rules (option
length disparities in tokens, characters, bytes and words; share of multi-byte Turkish letters);
rankings and their agreement across rules; tokenisation statistics; the 25-shot harness check
against the model-card numbers; the cross-hardware variation measured in the pilot.

## 9. Commitments

The analysis is run once, after all three models have finished all primary tasks; there are no
interim looks at the primary results. Every contrast is reported whatever its verdict. Code and
per-item outputs are released with the preprint.
