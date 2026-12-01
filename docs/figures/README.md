# Important-error figures

- [Bar chart](important_errors_bar.pdf): important I + S + D counts for each recording and model.
- [Boxplot](important_errors_boxplot.pdf): total important errors and separate I/S/D distributions across eight recordings. Small uses diagonal hatching. Each dot represents one recording.

I = insertions, S = substitutions, D = deletions. Counts are word-level edits labelled important, rather than distinct clinical incidents. Importance labels follow whether an error clearly changes meaning or could mislead EMS personnel; they have not been independently checked against audio or clinically validated.

## Source and model settings

These PDFs are unchanged copies of the selected local snapshot `results/error_importance/charts/20261201T032922Z_important_errors/`, generated on November 30, 2026 (America/New_York).

- Whisper Turbo: [configuration](../../configs/whisper_turbo_repetition_fix.json), profile `no_previous_text`; previous-text conditioning disabled.
- Whisper Small: [configuration](../../configs/whisper_small_uniform.json), profile `uniform_skip_zero`; temperature fallback `[0.2, 0.4, 0.6, 0.8, 1.0]` and previous-text conditioning enabled for all recordings.
- Both use the current numeric-normalized WER alignment and the existing importance classifications.

## Generate updated figures

Activate the project Python environment, then run from the repository root:

```bash
PYTHONPATH=src python -m ems_stt.importance_statistics
```

The [plotting script](../../src/ems_stt/importance_statistics.py) checks classification counts against the selected WER results and creates a new local chart folder. It does not transcribe recordings or change labels. Local current evaluations and importance classifications are required; they are ignored by Git and must be restored separately after cloning. Updating those local results does not automatically replace the published PDFs in this folder.
