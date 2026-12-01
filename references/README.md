# Reference data

- `transcripts/`: the six source DOCX reference texts. Keep their original wording and filenames.
- `manifests/whisper_turbo.json`: current six-recording Turbo selection.
- `manifests/whisper_small.json`: current six-recording Small selection.
- `manifests/archive/`: the former three-recording selections for historical reproduction.

Each manifest maps an audio ID to an audio file, source reference and exact saved prediction, with hashes and reference provenance. The documents were supplied by the user; the assistant did not independently listen to the audio. Reference edits require an updated version and approved hash before rescoring.
