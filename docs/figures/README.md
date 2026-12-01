# Capstone figures

Current figures are listed first. Earlier versions and diagnostic plots are in the [historical archive](archive/README.md). Current chart labels use the instructor reference initials; historical figures retain their original labels.

| Current chart | PNG | PDF |
|---|---|---|
| Transcription time | [Preview](transcription_time.png) | [Download](transcription_time.pdf) |
| All I/S/D errors | [Preview](isd_boxplot.png) | [Download](isd_boxplot.pdf) |
| Important errors by recording | [Preview](important_errors_bar.png) | [Download](important_errors_bar.pdf) |
| Important-error distributions | [Preview](important_errors_boxplot.png) | [Download](important_errors_boxplot.pdf) |

## Recording labels

| Internal audio ID | Chart label |
|---|---|
| `sample_01` | AW |
| `chris` | CM |
| `k` | KP |
| `je` | JE |
| `cz` | CZ |
| `dd` | DD |
| `jm` | JM |
| `ac` | AC |

## Current settings and meaning

- Turbo uses [no_previous_text](../../configs/whisper_turbo_repetition_fix.json). Small uses [uniform_skip_zero](../../configs/whisper_small_uniform.json) for all eight recordings. Small uses diagonal hatching. These descriptions apply to the current figures, not every historical experiment.
- The timing bars show the median of three measured transcription runs per recording. Model loading, warm-up and file I/O are excluded.
- I = insertions, S = substitutions, D = deletions. The I/S/D boxplot includes all word errors; the two important-error charts include only edits labelled important.
- Boxplot dots represent recording-level observations. Counts are word-level edits rather than distinct clinical incidents. Importance labels follow clear changes in meaning or potential EMS misunderstanding and have not received independent audio or clinical validation.

## Source snapshots

| Current chart | Local source folder |
|---|---|
| Transcription time | `results/timing/20261116T033432Z_930c315a` |
| All I/S/D errors | `results/error_statistics/20261116T034140Z_a96859b1` |
| Important errors by recording | `results/error_importance/charts/20261201T032922Z_important_errors` |
| Important-error distributions | `results/error_importance/charts/20261201T032922Z_important_errors` |

The [file manifest](figures_manifest.json) maps every local source image to its published copy and records its SHA-256 checksum. Byte-identical duplicates share one copy. Current figures were redrawn with the same input values to standardize recording labels. Transcription outputs, metrics and historical figures are unchanged. Historical figures are retained as historical evidence and may use older data or model settings.

## Generate future results

See the [workflow](../workflow.md). The reusable [important-error plotting script](../../src/ems_stt/importance_statistics.py) can be run from the repository root after activating the project environment:

```bash
PYTHONPATH=src python -m ems_stt.importance_statistics
```

Reproduction requires the local evaluations and importance classifications, which are excluded from Git. Updated local results do not automatically replace the published figure copies. Recordings, reference documents, model weights and raw transcripts remain local.
