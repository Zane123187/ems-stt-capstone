# Everyday workflow

## Inspect existing results

Open [current evaluations](../results/evaluations/current/README.md) for Small and optimized Turbo. Each model has its own clearly named folder with all eight alignments and error tables. Older baseline/punctuation comparisons are in `archive/`. The current selection is pinned; future scoring runs create separate directories unless explicitly selected.

1. Open [the transcription index](../outputs/README.md) for the pinned current profiles and historical runs.
2. Open [the results overview](../results/README.md) for the matching WER or timing evidence.
3. Read `*_errors.md` for a compact error table, or `*_alignment.txt` for REF/HYP alignment.

REF is the human reference, HYP is the model prediction. `numeric` scoring includes punctuation normalization, then standard number-format normalization; it does not rewrite contractions, compounds, medication names, negation or ambiguous shorthand.

## Run a new transcription

Activate `ems-stt`, change into the project root and use one of these:

```bash
PYTHONPATH=src python -m ems_stt --audio "audio/original/2026_09_29 (K).wav" --audio-id k
PYTHONPATH=src python -m ems_stt --config configs/whisper_turbo_repetition_fix.json --audio "audio/original/2026_09_29 (K).wav" --audio-id k
PYTHONPATH=src python -m ems_stt --config configs/whisper_small_uniform.json --audio "audio/original/2026_09_29 (K).wav" --audio-id k
```

New output paths are `outputs/<model>/<profile>/<audio_id>/<run_id>/`. Every run has a unique ID. A fresh transcription does not silently change the evaluation selection.

## Recalculate evaluation

Current baseline predictions:

```bash
PYTHONPATH=src python -m ems_stt.compare_numbers
```

Selected repetition-fix predictions:

```bash
PYTHONPATH=src python -m ems_stt.evaluate --manifest references/manifests/current_whisper_turbo.json --normalization numeric
```

These commands score saved text without running a speech model. To select a newer prediction, update the intended manifest path explicitly. Current manifests in `references/manifests/current_whisper_*.json` pin the selected results. Other manifests retain historical baseline selections.

## Timing

Run the selected Turbo repetition-fix profile against uniform Small:

```bash
PYTHONPATH=src python -m ems_stt.benchmark --turbo-config configs/whisper_turbo_repetition_fix.json --small-config configs/whisper_small_uniform.json --turbo-manifest references/manifests/current_whisper_turbo.json --small-manifest references/manifests/current_whisper_small.json --repeats 3
```

[Latest timing chart](../results/timing/20261116T033432Z_930c315a/transcription_time.pdf) · [Timing details](../results/timing/README.md).

Omitting the configuration arguments runs both original baselines. Each run freezes its configurations in `configs.json`, retains all trial outputs, and creates a new timing directory. Each bar is the median of three runs. Model loading, warm-up and file I/O are excluded; both models use CPU, FP32 and four threads. To redraw saved results without transcription:

```bash
PYTHONPATH=src python -m ems_stt.benchmark --plot-only results/timing/20261116T033432Z_930c315a
```

## Uniform Small update

All eight current Small recordings now use `configs/whisper_small_uniform.json`: temperature `[0.2, 0.4, 0.6, 0.8, 1.0]`, previous-text conditioning enabled. Original baseline and AC-only configs/results remain historical. Turbo is unchanged.

## Important-error charts

Use the existing importance classifications and current selected evaluations:

```bash
PYTHONPATH=src python -m ems_stt.importance_statistics
```

This creates a new folder under `results/error_importance/charts/` with bar and box plots in PNG/PDF, counts and AVG/SD/median tables. It checks the classifications against the selected WER counts, and stops if they are stale. It does not transcribe audio or change labels. To redraw a saved snapshot, use `--plot-only results/error_importance/charts/<run_id>`.
