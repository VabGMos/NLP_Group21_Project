# Robustness and OOD evaluation data

Evaluation sets for comparing zero-shot, few-shot and LoRA-adapted models on NLI.
Everything is built by `src/robustness/`, with one global seed (`seed: 42`) and all
settings in [`configs/robustness.yaml`](../../configs/robustness.yaml).
Generated files in this folder are gitignored; `human/` and this README are tracked.

## Row format (JSONL, one file per condition)

`id`, `source_id` (pairs shifted rows with their original item), `condition`,
`language` (`en`/`de`/`gsw`), `premise`, `hypothesis`, `label`
(`entailment` | `neutral` | `contradiction`), `meta` (edit details, genre, paraphraser...).

Load a condition in the structure the existing code expects (integer labels in the same
order as `src.dataset.LABEL_NAMES`; `PairDataset.from_dataframe` works directly):

```python
from src.robustness.loader import load_condition
df = load_condition("xnli_de")  # columns: premise, hypothesis, label (int), label_name, id, ...
```

## Stages (each rerunnable on its own; run from the repo root)

| Stage | Command | Output |
|---|---|---|
| English eval set | `uv run python -m src.robustness.build_original` | `original_en` |
| XNLI | `uv run python -m src.robustness.build_xnli` | `xnli_en`, `xnli_de`, `reports/xnli_report.json` |
| Swiss template | `uv run python -m src.robustness.swiss_template` | `human/swiss_template.csv`, `human/swiss_key.csv` |
| Swiss import | `uv run python -m src.robustness.swiss_import` | `swiss_gsw`, `swiss_matched_de`, `swiss_matched_en` |
| Paraphrases | `uv run --group paraphrase python -m src.robustness.paraphrase_gen` | `paraphrase_original/_premise/_hypothesis`, `reports/paraphrase_quality.csv`, `human/paraphrase_review.csv` |
| Paraphrase review | `uv run python -m src.robustness.paraphrase_review` | `*_filtered` sets, `reports/paraphrase_review_summary.json` |
| Attacks | `uv run python -m src.robustness.attacks` | `attack_negation`, `attack_control`, `attack_long_premise`, `attack_typo` |
| Manifest | `uv run python -m src.robustness.manifest` | `manifest.json` (rows, label distribution, seed, source, version) |
| Tests | `uv run python -m pytest tests/robustness` | |

## How each set is built and what it is compared against

- **`original_en`**: SNLI test split (`stanfordnlp/snli`), rows with label `-1` dropped, as in
  `src/dataset.py`. IDs are `snli_test_<row index in the original split>`. Baseline for the
  paraphrase and attack conditions.
- **`xnli_en`, `xnli_de`**: the official human-translated XNLI-1.0 test split (5,010 items), read from the
  official release (it carries `pairID`, `genre`, string labels) and cross-checked row by row against
  `facebook/xnli` (0 mismatches). English and German are aligned by `pairID`; labels, genre and
  promptID agree. `xnli_de` is compared to `xnli_en`. Duplicate premise-hypothesis pairs between
  SNLI train and `xnli_en`: see `reports/xnli_report.json`.
- **`swiss_*`**: 15 class-balanced XNLI items (5 per class; `swiss.n_items` in the config; every first 3k rows are balanced). The Swiss German is written
  by hand in `human/swiss_template.csv`; no text is generated. Gold labels live only in
  `human/swiss_key.csv`. `swiss_gsw` is compared against `swiss_matched_de` and `swiss_matched_en`, which
  contain exactly the same completed IDs. The importer rejects missing halves, unchanged copies of the
  German (override with `--keep-identical`), and duplicate/unknown IDs; rows with both cells empty are
  "pending". Edits to the German/English columns are ignored (canonical XNLI text is used).
  The CSV is UTF-8 with BOM so Excel shows umlauts; save it as UTF-8.
- **`paraphrase_*`**: 300 class-balanced SNLI test items (`paraphrase_original`); `paraphrase_premise` rewrites only the
  premise, `paraphrase_hypothesis` only the hypothesis. Compared against `paraphrase_original`. The paraphraser sees only
  the single sentence (never the label or the other sentence), is a non-Qwen local Hugging Face model
  (`paraphrase.backend`/`model` in the config), and every raw output plus model, revision, prompt and sampling settings
  is cached/recorded (`cache/paraphrase_cache.jsonl`, `manifest.json`). Per item: word Jaccard, length ratio, unchanged
  outputs and number/negation flags (`reports/paraphrase_quality.csv`). Flagged items are kept. 100 random rewritten
  pairs (50 per condition) are exported to `human/paraphrase_review.csv`; fill in `meaning_preserved`, `fluent`,
  `label_still_holds` (yes/no). `paraphrase_review` summarises it and writes `*_filtered` sets over the same item
  set (removing items whose rewrite was judged not meaning- or label-preserving; `--drop-auto-flagged` also removes
  rule-flagged items, `--require-fluent` also removes disfluent ones). No NLI model is used for validation or filtering.
- **`attack_*`**: full `original_en`, gold label kept. Appended text goes before the trailing run of `.`/`!`/`?`
  (or at the end). `attack_negation`: hypothesis + ` and false is not true`; `attack_control`: hypothesis +
  ` and true is true`; `attack_long_premise`: premise + five times ` and true is true`; `attack_typo`: swaps two adjacent
  inner letters of one content word (alphabetic, >= 4 letters, not a stopword, first/last letter kept, word must
  change), chosen deterministically from the seed and `source_id`; the original and edited word are in `meta`.
  Items with no qualifying word are skipped and logged in `reports/attack_typo_skipped.json`.

## Evaluating the models (project_3/robustness_eval)

Models and conditions are listed in [`configs/robustness_eval.yaml`](../../configs/robustness_eval.yaml)
(zero-shot and few-shot prompted Qwen from `project_3/topic1`, three seeds of the final LoRA adapter from
`project_3/2_fine_tuning`). Two stages, each rerunnable:

```bash
sbatch project_3/eval_robustness.sh                       # GPU: predictions -> data/robustness/eval/predictions/<model>/<condition>.jsonl
python -m project_3.robustness_eval.summarise             # CPU: results_by_condition.csv, comparisons.csv, summary.md, figure
```

`comparisons.csv` scores each shifted condition against its reference on the same `source_id`s (accuracy change with
a paired bootstrap interval, share of flipped predictions, exact McNemar p-value); the LoRA seeds also get a mean row.
`original_en` doubles as a check: its accuracy must reproduce the stored SNLI test accuracy of each model.

## Known limitations

- XNLI German is human-translated text, so it carries translation artefacts; it also shifts genre/domain
  (MultiNLI-style genres) relative to SNLI, so the drop on `xnli_de` mixes language and domain shift. Use `xnli_en` to separate them.
- Typos can occasionally turn a word into another valid word and change the meaning; no dictionary check is done.
- Paraphrases can change meaning or the label even without a flag; only the 100 reviewed pairs get human judgments,
  so the filtered sets only remove items that were reviewed (or rule-flagged with `--drop-auto-flagged`).
- DIPPER is control-code driven and ignores the instruction prompt in the config; with `hf_chat` the prompt is used
  but small models often add commentary instead of returning only the sentence (flagged by length ratio).
- Attack suffixes are appended after text that ends in a quote or bracket instead of before the punctuation.
- Swiss German varies by dialect; the `dialect` column should be filled so results can be broken down.
- SNLI and XNLI have different label noise levels; absolute accuracies are not comparable across them.
