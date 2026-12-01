# Decoding configurations

| File | Use | Output profile |
|---|---|---|
| `whisper_turbo.json` | Original Turbo baseline | `baseline` |
| `whisper_small.json` | Original Small baseline | `baseline` |
| `whisper_turbo_repetition_fix.json` | Turbo with previous-window text conditioning disabled | `no_previous_text` |

All use CPU, FP32, four threads and automatic language detection. The repetition-fix configuration uses the same Turbo weights. Select it explicitly with `--config`; the default remains the original Turbo baseline. The optional `profile` field controls the output subdirectory and is recorded in new metadata.
