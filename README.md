# EMS Speech-to-Text Capstone

Eight EMS recordings; Whisper Turbo and Small. The optional Turbo repetition-fix profile uses the same weights with previous-window text conditioning disabled.

## Start here

For all current WER and REF/HYP comparisons, open [the unified evaluation index](results/evaluations/current/README.md). Small uses the uniform_skip_zero profile for all eight recordings; Turbo uses the no-previous-text repetition fix.

| What you need | Open |
|---|---|
| Transcripts: baseline versus repetition fix | [Output index](outputs/README.md) |
| WER, time chart and repetition experiment | [Results overview](results/README.md) |
| Commands and everyday workflow | [Workflow guide](docs/workflow.md) |
| Scoring and normalization rules | [Evaluation guide](docs/evaluation.md) |
| Model/configuration choices | [Config guide](configs/README.md) |

## Directory structure

```text
capstone/
├── audio/original/                   # Original WAVs
├── references/
│   ├── transcripts/                  # Source reference DOCX files
│   └── manifests/                    # Baseline selections; older selections in archive/
├── configs/                          # Turbo baseline, Small baseline, Turbo repetition fix
├── models/whisper/                   # Existing downloaded weights
├── src/ems_stt/                      # Python implementation
├── tests/                            # Automated checks
├── outputs/
│   ├── whisper_turbo/
│   │   ├── baseline/<audio_id>/<run_id>/
│   │   ├── no_previous_text/<audio_id>/<run_id>/
│   │   └── archive/<audio_id>/<run_id>/
│   └── whisper_small/
│       ├── baseline/<audio_id>/<run_id>/
│       └── archive/<audio_id>/<run_id>/
├── results/
│   ├── evaluations/                  # Baseline numeric comparison; older experiments in archive/
│   ├── repetition_experiments/       # Turbo decoding comparison and optimized WER
│   └── timing/                       # Updated Turbo / Small timing; historical charts in archive/
├── docs/                             # Workflow, evaluation and reorganization notes
└── requirements-lock.txt             # Existing environment package versions
```

## Run from the project root

```bash
conda activate /Users/elsaandannaforever/.conda/envs/ems-stt
cd ~/Desktop/capstone
```

Original Turbo baseline:

```bash
PYTHONPATH=src python -m ems_stt --audio "audio/original/2026_09_29 (K).wav" --audio-id k
```

Turbo repetition-fix profile:

```bash
PYTHONPATH=src python -m ems_stt --config configs/whisper_turbo_repetition_fix.json --audio "audio/original/2026_09_29 (K).wav" --audio-id k
```

Small uniform configuration:

```bash
PYTHONPATH=src python -m ems_stt --config configs/whisper_small_uniform.json --audio "audio/original/2026_09_29 (K).wav" --audio-id k
```

IDs: `sample_01`, `chris`, `k`, `je`, `cz`, `dd`, `jm`, `ac`. Keep both quotes around paths containing spaces. Each run creates a unique directory and prints `OUTPUT_DIR`. Input is 16 kHz mono WAV; CPU, FP32, four threads. Model predictions require review.

## Score or benchmark

```bash
PYTHONPATH=src python -m ems_stt.compare_numbers
PYTHONPATH=src python -m ems_stt.benchmark --turbo-config configs/whisper_turbo_repetition_fix.json --turbo-manifest references/manifests/current_whisper_turbo.json --small-manifest references/manifests/current_whisper_small.json --small-config configs/whisper_small_uniform.json
PYTHONPATH=src python -m unittest discover -s tests
```

The first command scores the saved baseline predictions with punctuation-only and numeric rules. The second measures Turbo with the repetition-fix profile and Small with its uniform_skip_zero settings, three times per recording. Omitting `--turbo-config` uses the original Turbo baseline. See the [workflow guide](docs/workflow.md) to score optimized predictions or redraw a saved chart.

The [current time chart](results/timing/README.md) uses freshly measured repetition-fix Turbo and uniform Small runs. Earlier baseline timing records are retained; Small WER and error tables were recalculated for this update. The repetition-fix profile removed long loops on K/JE in our checks, with WER tradeoffs on other recordings; read [the controlled experiment](results/repetition_experiments/20261102T161352Z_065ff12f/README.md) before comparing profiles.

Original audio, reference documents, weights and valid experimental evidence are retained. [Latest directory changes](docs/profile_organization.md) · [Earlier reorganization](docs/reorganization.md). No package reinstall is required.

## Uniform Small update

All eight current Small recordings now use `configs/whisper_small_uniform.json`: temperature `[0.2, 0.4, 0.6, 0.8, 1.0]`, previous-text conditioning enabled. Original baseline and AC-only configs/results remain historical. Turbo is unchanged.

## GitHub repository and local data

This repository tracks the Python source, tests, decoding configurations, dependency versions, reference manifests and usage documentation. WAV recordings, source reference documents, model weights and generated experiment files stay local and are excluded by `.gitignore`. A fresh clone needs those local inputs restored before transcription or evaluation can run. Result links elsewhere in this guide refer to local files that are not included in GitHub.

Existing users can keep using their current Conda environment; adding Git does not change Python packages or model files. The dependency lock records the existing environment rather than a new installation performed by this repository setup.

## Commit future changes

From the project folder:

```bash
git status
git diff
git add -- src tests configs docs references README.md requirements-lock.txt .gitignore
git diff --cached --stat
git commit -m "Describe the code change"
git push
```

Review staged files before committing. Ignored data and model files remain on your computer. In VS Code, the Source Control panel can also stage, commit and push the same repository. A commit records a local version; pushing sends committed changes to the private GitHub repository.
