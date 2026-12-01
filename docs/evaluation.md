# Evaluation guide

Use the `ems-stt` environment and run commands from the project root.

```bash
PYTHONPATH=src python -m ems_stt.evaluate --normalization punctuation
PYTHONPATH=src python -m ems_stt.evaluate --manifest references/manifests/whisper_small.json --normalization punctuation
```

The default manifest now selects all six Turbo recordings. IDs are `sample_01`, `chris`, `k`, `je`, `cz`, `dd`; add `--audio-id cz` to evaluate one. Each command creates a new result directory without running a speech model. Exit code 2 indicates incomplete evaluation.

## Punctuation scoring comparison

```bash
PYTHONPATH=src python -m ems_stt.compare_normalization
```

This compares `basic` and `punctuation` rules for the same twelve saved predictions. Both reference and hypothesis receive the same rule. The baseline is `ems_basic_v1`; current punctuation scoring is `ems_punctuation_v2`. Older results retain their recorded rule.

Punctuation scoring lowercases text, standardizes apostrophes/dashes, replaces formatting punctuation with spaces and collapses whitespace. Internal apostrophes, numeric separators (including commas), decimals, signs, ratios, percent and unit symbols are retained. Examples: `-.5`, `1,000`, `1.20`, `120/80`, `mg/kg`, `97%`; `seventy-two` becomes `seventy two`. It does not convert number words to digits, expand contractions, delete repetitions or rewrite medical terms.

WER = (substitutions + deletions + insertions) / reference words. WER can exceed 100%; it is not clinical accuracy. Token-boundary changes can alter the denominator and raise WER. Pooled WER sums errors and reference words across recordings; it differs from averaging per-recording WER.

## Sources and files

Source documents are in `references/transcripts/`; current selections are in `references/manifests/`. Hash and reference-coverage checks guard against accidental mismatches. Chris uses the user-approved corrected v4. No independent audio review by the assistant is claimed.

DOCX references are read without rewriting them; unresolved tracked changes are rejected. Each evaluation saves `summary.md`, `metrics.csv`, `metrics.json`, word alignments, extracted reference snapshots and normalized REF/HYP snapshots. REF means reference; HYP means model prediction; S/D/I mean substitution/deletion/insertion. Empty-reference output is reported separately.

Start with [the result index](../results/evaluations/README.md). Historical evaluations and earlier selection manifests remain in `archive/` directories. Directory relocation is documented in [reorganization notes](reorganization.md).

## Number-normalized supplemental WER

Use `--normalization numeric` (`ems_numeric_v1`) or run `PYTHONPATH=src python -m ems_stt.compare_numbers` for both models and a punctuation-only baseline. Existing `basic` and `punctuation` rules remain frozen; the default is still `basic`.

After punctuation-v2 normalization, standard English cardinal numbers are converted to digits. Explicit hundred/thousand/million grouping is supported; decimals use digit-by-digit fractional words. Decimal trailing zeros are normalized (`1.20` and `1.2`), correctly grouped numeric commas are removed (`1,000` and `1000`), and percent spelling is standardized (`94%` and `94 percent`). Signs and identifier-like leading zeros are preserved. Each conversion is recorded in `*_numeric_changes.csv`; its input positions refer to punctuation-normalized tokens.

Ambiguous number sequences remain separate: `one twenty` → `1 20`, `four five` → `4 5`, and `six fifteen` → `6 15`. No clock-time, radio-identifier or shorthand interpretation is inferred. This intentionally leaves some formatting differences for human review. Numeric values, negation, units, drug names, self-corrections and repeated speech remain subject to scoring. Contractions and compounds are not automatically expanded or merged. This is a declared supplemental scoring representation, not a correction to the source document or recognition output.

`*_errors.md` contains compact REF/HYP error chunks with word-level S/D/I counts. `*_errors.csv` adds context and zero-based normalized token positions. The legacy alignment text now wraps at 100 columns in new runs. Error chunks can contain several words; their counts sum to the metric totals. A minimum-edit alignment is not always unique, so normalization may change which errors are assigned S, D or I. Numeric normalization also changes the reference denominator; compare totals and denominators, not only WER percentages.

The combined numeric comparison provides `comparison.csv` (both metrics and S/D/I), `numeric_changes.csv` (all conversions) and `remaining_errors.csv` (all remaining error chunks with context). These files identify differences for review; they do not infer clinical impact.
