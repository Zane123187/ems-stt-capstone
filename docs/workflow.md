# Project commands and everyday workflow

Run commands in the VS Code terminal. Start with section 1 whenever you open a new terminal, then choose the task you need. You do not need to run every section in order.

| Task | Section | Runs speech models? |
|---|---|---|
| Open existing transcripts, scores and figures | [2](#2-open-existing-results) | No |
| Transcribe one recording | [3](#3-transcribe-one-recording) | Yes |
| Transcribe all selected recordings | [4](#4-transcribe-all-selected-recordings) | Yes |
| Calculate WER and REF/HYP alignments | [5](#5-calculate-wer-and-alignments) | No |
| Compare text-normalization rules | [6](#6-compare-text-normalization-rules) | No |
| Measure time and create a time bar chart | [7](#7-measure-transcription-time) | Yes |
| Summarize I/S/D and create a boxplot | [8](#8-create-isd-statistics-and-a-boxplot) | No |
| Create important-error bar and box plots | [9](#9-create-important-error-charts) | No |
| Check code, view help and commit changes | [10](#10-check-code-and-save-changes-to-github) | No |

## 1. Start the project environment

```bash
conda activate /Users/elsaandannaforever/.conda/envs/ems-stt
cd /Users/elsaandannaforever/Desktop/capstone
```

Check the interpreter and current folder if needed:

```bash
python -c "import sys; print(sys.executable)"
pwd
```

The interpreter should be `/Users/elsaandannaforever/.conda/envs/ems-stt/bin/python` and the folder should end in `/Desktop/capstone`. The existing environment and model weights are already installed; these commands do not reinstall them. `PYTHONPATH=src` makes the project package available for each command below.

Current configurations:

| Model | Configuration file | Output profile |
|---|---|---|
| Turbo | `configs/whisper_turbo_repetition_fix.json` | `no_previous_text` |
| Small | `configs/whisper_small_uniform.json` | `uniform_skip_zero` |

Turbo disables previous-text conditioning. Small uses temperature fallback `[0.2, 0.4, 0.6, 0.8, 1.0]` and keeps previous-text conditioning enabled for every recording. Both use CPU, FP32 and four threads. These settings are in the JSON configuration files; the transcription command has no `--temperature` option. Small uses sampling, so rerunning it can produce different text with the same configuration.

## 2. Open existing results

| What you want | Where to look |
|---|---|
| Selected transcripts and historical outputs | [Output index](../outputs/README.md) |
| Current WER and comparisons | [Current evaluation index](../results/evaluations/current/README.md) |
| Compact REF/HYP error tables | `results/evaluations/current/whisper_turbo/*_errors.md` and `whisper_small/*_errors.md` |
| Word-by-word alignments | The same model folders, in `*_alignment.txt` |
| Current time chart | [Timing index](../results/timing/README.md) |
| All-error I/S/D statistics and boxplot | [I/S/D index](../results/error_statistics/README.md) |
| Important/unimportant classifications and charts | [Importance index](../results/error_importance/README.md) |
| Figure copies published to GitHub | [Figure index](figures/README.md) |

REF means the human reference; HYP means the model prediction. Normalized files contain the scoring representation, rather than a replacement for the original model transcript. GitHub includes the published figure copies; ignored recordings, reference documents and local results must be restored separately after cloning.

## 3. Transcribe one recording

Turbo with the current repetition-fix configuration:

```bash
PYTHONPATH=src python -m ems_stt --config configs/whisper_turbo_repetition_fix.json --audio "audio/original/2026_09_29 (K).wav" --audio-id k
```

Small with the current uniform configuration:

```bash
PYTHONPATH=src python -m ems_stt --config configs/whisper_small_uniform.json --audio "audio/original/2026_09_29 (K).wav" --audio-id k
```

To use another recording, change both `--audio` and `--audio-id`:

| Internal audio ID | Chart label | WAV path |
|---|---|---|
| `sample_01` | AW | `audio/original/live_recording_2026-09-14 10-09-27.353607_0.wav` |
| `chris` | CM | `audio/original/2026_09_14 (Chris).wav` |
| `k` | KP | `audio/original/2026_09_29 (K).wav` |
| `je` | JE | `audio/original/2026_10_02 (JE).wav` |
| `cz` | CZ | `audio/original/2026_10_20 (CZ).wav` |
| `dd` | DD | `audio/original/2026_10_20 (DD).wav` |
| `jm` | JM | `audio/original/2026_11_11 (JM).wav` |
| `ac` | AC | `audio/original/2026_11_11 (AC).wav` |

Chart labels match the instructor reference initials. Internal audio IDs and WAV paths remain the identifiers used by the commands and manifests.

Keep both quotation marks around a WAV path. If the terminal shows `dquote>`, press **Control+C**, then paste the complete command again. The current program accepts 16 kHz mono WAV input; it stops with an explicit error for unsupported input.

Each run prints `OUTPUT_DIR=...` and creates `outputs/<model>/<profile>/<audio_id>/<run_id>/`. Successful runs contain `transcript.txt`, `transcript.json`, `raw_response.json`, `validation.json` and `run.log`. Check `status` in `transcript.json`: a failed run also has an output directory. Existing runs are not overwritten.

Always specify the intended `--config`: omitting it uses the original Turbo baseline. Original baselines are still available through `configs/whisper_turbo.json` and `configs/whisper_small.json`.

## 4. Transcribe all selected recordings

This optional batch runs both current model configurations sequentially on the recordings listed in their current manifests. It normally makes 16 new transcription runs. Paste the complete block, including the final `PY`:

```bash
PYTHONPATH=src python - <<'PY'
import json
import subprocess
import sys
from pathlib import Path

jobs = []
for model, config in [
    ("turbo", "configs/whisper_turbo_repetition_fix.json"),
    ("small", "configs/whisper_small_uniform.json"),
]:
    manifest = Path(f"references/manifests/current_whisper_{model}.json")
    for item in json.loads(manifest.read_text())["items"]:
        audio = Path(item["audio_path"])
        if not audio.is_file():
            raise FileNotFoundError(audio)
        jobs.append((config, str(audio), item["audio_id"]))

for config, audio, audio_id in jobs:
    subprocess.run([
        sys.executable, "-m", "ems_stt", "--config", config,
        "--audio", audio, "--audio-id", audio_id,
    ], check=True)
PY
```

The batch stops if a transcription fails. It creates new output folders, without modifying the manifests or selecting the new predictions for scoring.

## 5. Calculate WER and alignments

Score the saved predictions currently selected for Turbo:

```bash
PYTHONPATH=src python -m ems_stt.evaluate --manifest references/manifests/current_whisper_turbo.json --normalization numeric
```

Score the saved predictions currently selected for Small:

```bash
PYTHONPATH=src python -m ems_stt.evaluate --manifest references/manifests/current_whisper_small.json --normalization numeric
```

To score only one recording, add `--audio-id`, for example:

```bash
PYTHONPATH=src python -m ems_stt.evaluate --manifest references/manifests/current_whisper_small.json --normalization numeric --audio-id ac
```

These commands use saved text. They create a new folder under `results/evaluations/whisper_turbo/` or `whisper_small/`, print its path, and save `summary.md`, `metrics.csv`, `metrics.json`, alignments, error tables and the reference/normalized text used for scoring. Numeric normalization includes punctuation handling and standard number-format normalization, such as `five` and `5`. It does not remove repeated speech or infer medical corrections.

### Choose a newly transcribed output before scoring it

Rerunning section 3 or 4 does not change the selected output. To score a new prediction, explicitly set that recording's `hypothesis` in the appropriate manifest to the new **`transcript.json`** path, relative to the project root. Then run the matching WER command above. Preserve the previous manifest if you need to reproduce its selection.

Human reference files belong in `references/transcripts/`; supported formats are UTF-8 TXT and DOCX. If a reference changes, verify its audio coverage and update its approved `reference_sha256`, `reference_version` and review information before scoring. Do not remove the hash check to bypass a changed reference.

New evaluations do not automatically replace `results/evaluations/current/`. The I/S/D and importance charts below use the evaluation pinned by `results/evaluations/current/selection.json`. Selecting new current results is a separate reviewed step: keep the selected metrics, normalized text, alignments, configuration and reference versions together. There is no single command that safely promotes a run and updates every table and classification.

## 6. Compare text-normalization rules

Compare basic scoring against punctuation normalization for the current saved predictions:

```bash
PYTHONPATH=src python -m ems_stt.compare_normalization --turbo-manifest references/manifests/current_whisper_turbo.json --small-manifest references/manifests/current_whisper_small.json
```

Output: a new `results/evaluations/punctuation_comparison/<run_id>/` folder.

Compare punctuation normalization against numeric normalization:

```bash
PYTHONPATH=src python -m ems_stt.compare_numbers --turbo-manifest references/manifests/current_whisper_turbo.json --small-manifest references/manifests/current_whisper_small.json
```

Output: a new `results/evaluations/numeric_comparison/<run_id>/` folder. Both commands preserve the original transcripts and references. Always pass the current manifests explicitly; these comparison tools otherwise default to the historical baseline manifests.

## 7. Measure transcription time

This command reruns both models on all selected recordings, three measured times per recording, with a warm-up for each model:

```bash
PYTHONPATH=src python -m ems_stt.benchmark --turbo-config configs/whisper_turbo_repetition_fix.json --small-config configs/whisper_small_uniform.json --turbo-manifest references/manifests/current_whisper_turbo.json --small-manifest references/manifests/current_whisper_small.json --repeats 3
```

Output: a new `results/timing/<run_id>/` folder containing:

- `transcription_time.png` and `.pdf`: paired timing bars.
- `trials.csv`: all measured runs; `per_audio.csv`: each recording's median/min/max/RTF; `models.csv`: the mean of recording medians.
- `configs.json`, metadata, logs and `trial_outputs/`: the exact settings and predictions from the timing trials.

The timer includes audio feature extraction and decoding, and excludes model loading, warm-up, audio reading and file saving. Bars show recording medians; error bars show the observed minimum and maximum. Timing-trial predictions are separate from the transcripts currently selected for WER. A new benchmark does not automatically update current evaluations or the published GitHub figures.

To redraw the current timing snapshot with its saved styling, without running models:

```bash
PYTHONPATH=src python results/timing/20261116T033432Z_930c315a/selected_plot_source.py
```

The general redraw command is also available:

```bash
PYTHONPATH=src python -m ems_stt.benchmark --plot-only results/timing/20261116T033432Z_930c315a
```

It reads the saved `per_audio.json` and uses the main script's plot style. Both redraw commands replace only the chart images in the named timing folder; they do not measure new times or replace the original trial records. For a newer benchmark, point `--plot-only` at its printed output folder.

## 8. Create I/S/D statistics and a boxplot

```bash
PYTHONPATH=src python -m ems_stt.error_statistics --selection results/evaluations/current/selection.json
```

Output: a new `results/error_statistics/<run_id>/` folder with `counts.csv`, `summary_statistics.csv`, `summary.md`, and `isd_boxplot.png` / `.pdf`. It includes all I/S/D errors from the selected current evaluations. AVG and median use one count per recording; SD is sample standard deviation, using `n - 1`. Small has diagonal hatching. The command does not create or update an Excel workbook.

To redraw the existing current boxplot from its saved counts and styling:

```bash
PYTHONPATH=src python results/error_statistics/20261116T034140Z_a96859b1/selected_plot_source.py
```

This replaces that folder's plot images and `boxplot_statistics.json`, without transcribing audio or recalculating WER.

## 9. Create important-error charts

```bash
PYTHONPATH=src python -m ems_stt.importance_statistics --importance-dir results/error_importance/20261116T170617Z_eight_recordings --selection results/evaluations/current/selection.json
```

Output: a new `results/error_importance/charts/<run_id>/` folder with important-error bar/box plots in PNG/PDF, `important_counts.csv`, `summary_statistics.csv` and a README. The bar chart compares important I+S+D per recording. The boxplot shows important totals and separate important I/S/D distributions.

The script uses existing importance labels and checks that they match the selected WER results. It does not classify new errors. If predictions, references or selected evaluations change, review the importance labels and reconcile their counts before regenerating the charts. Do not rerun an archived `classification_source.py` as an automatic update command; it contains decisions for a specific older snapshot.

To redraw the saved important-error charts without reading newer classifications:

```bash
PYTHONPATH=src python -m ems_stt.importance_statistics --plot-only results/error_importance/charts/20261201T032922Z_important_errors
```

This replaces only the saved chart images and boxplot statistics in that folder. It does not update the classification workbook or published figure copies.

## 10. Check code and save changes to GitHub

Run the existing unit tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

The tests use controlled fixtures and mocks; they do not transcribe the eight real recordings.

View supported command options without running a transcription:

```bash
PYTHONPATH=src python -m ems_stt --help
PYTHONPATH=src python -m ems_stt.evaluate --help
PYTHONPATH=src python -m ems_stt.benchmark --help
PYTHONPATH=src python -m ems_stt.error_statistics --help
PYTHONPATH=src python -m ems_stt.importance_statistics --help
```

Before publishing new figure versions, copy the chosen PNG/PDF files into `docs/figures/` and update its README and file manifest. Generating a local plot does not automatically publish it. Source recordings, model weights, original references and raw results remain ignored by Git.

For a documentation-only change to this guide:

```bash
git status
git diff -- docs/workflow.md
git add -- docs/workflow.md
git diff --cached --stat
git commit -m "Update project command guide"
git push origin main
```

For figure changes, stage `docs/figures/` instead of the guide; for a code change, stage the specific source and test files you changed. Review the staged list before committing. Commit saves a local version; push uploads committed changes to GitHub.
