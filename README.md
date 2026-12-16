# Do scoring rules change which language model wins?

Likelihood-based multiple-choice evaluation of open-weight base language models under alternative
scoring rules (sum, per-token, per-character, per-byte, per-word, PMI, and letter-choice), in
Turkish and English on parallel items.

The pilot's design and decision rules are in [docs/pilot_protocol.md](docs/pilot_protocol.md); the
pre-registered main study is in [docs/main_protocol.md](docs/main_protocol.md)
(`configs/main.toml`, `python -m scoring_rules.analyze_main`). Changes after pre-registration go to
[docs/deviations.md](docs/deviations.md).

## Layout

| Path | Contents |
|---|---|
| `src/scoring_rules/data.py` | Dataset loaders pinned to Hub revisions; passage-level split |
| `src/scoring_rules/prompts.py` | Prompt templates (`native-v1`) |
| `src/scoring_rules/lm.py` | Continuation log-likelihoods (lm-evaluation-harness tokenisation) |
| `src/scoring_rules/rules.py` | Scoring rules and predictions |
| `src/scoring_rules/run.py` | Scores all tasks with one model and stores per-option log-likelihoods |
| `src/scoring_rules/analyze.py` | Cluster bootstrap, interactions, language contrast, decision report |
| `configs/` | `pilot.toml` (9B models, GPU) and `smoke.toml` (tiny models, CPU) |
| `splits/` | Belebele pilot/held-out passage assignment |
| `notebooks/colab_pilot.ipynb` | Runs the pilot on a Colab GPU |

## Running

```bash
pip install -e ".[dev]"
pytest                      # unit tests; the tiny-model tests download a few MB from the Hub

# pilot (needs a GPU with at least 24 GB and accepted licences for the gated models)
python -m scoring_rules.run --config configs/pilot.toml --model bilge-9b
python -m scoring_rules.run --config configs/pilot.toml --model gemma2-9b
python -m scoring_rules.run --config configs/pilot.toml --model qwen3-8b
python -m scoring_rules.analyze --config configs/pilot.toml
```

Per-option log-likelihoods are written to `results/pilot/raw/`, the analysis and
`report.md` to `results/pilot/analysis/`.

## Models and data

Bilge-9B-base is used under the Bilge Community License. Built with Bilge — https://bilge.gov.tr/license.
This project is independent and is not endorsed by TÜBİTAK or TÜBİTAK BİLGEM.

Gemma 2 is used under the Gemma Terms of Use; Qwen3-8B-Base under Apache 2.0.
Belebele and ARC-Challenge-TR are CC BY-SA 4.0.
