"""Run from project root: PYTHONPATH=src python -m ems_stt --audio PATH"""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def main():
    parser = argparse.ArgumentParser(description='Local Whisper transcription; no cloud upload.')
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/whisper_turbo.json')
    parser.add_argument('--audio-id', help='Optional recording label for the output directory.')
    args = parser.parse_args()
    config_error = None
    try:
        config = json.loads(args.config.read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise ValueError('Configuration must be a JSON object.')
    except Exception as exc:
        config, config_error = {}, exc
    model_label = re.sub(r'[^A-Za-z0-9_-]+', '_', str(config.get('model', 'unknown')))[:64]
    audio_label = re.sub(r'[^A-Za-z0-9_-]+', '_', args.audio_id or args.audio.stem).strip('_')[:96] or 'audio'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    profile_label = re.sub(r'[^A-Za-z0-9_-]+', '_', str(config.get('profile', 'baseline'))).strip('_')[:64] or 'baseline'
    output = ROOT / 'outputs' / f'whisper_{model_label}' / profile_label / audio_label / run_id
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, force=True, handlers=[logging.FileHandler(output / 'run.log'), logging.StreamHandler()])
    record = {'run_id': run_id, 'status': 'running', 'audio_file': str(args.audio.resolve()),
              'audio_id': args.audio_id or args.audio.stem, 'profile': profile_label,
              'text': None, 'segments': [], 'error': None, 'wer': None}
    started = time.perf_counter()
    try:
        import soundfile as sf
        if config_error is not None:
            raise config_error
        record['config'] = config
        record['input_sha256'] = hashlib.sha256(args.audio.read_bytes()).hexdigest()
        audio, sr = sf.read(args.audio, dtype='float32')
        if sr != 16000 or audio.ndim != 1:
            raise ValueError('This first baseline accepts only 16 kHz mono audio. Keep the original; explicit format adaptation is required for other inputs.')
        if audio.size == 0:
            raise ValueError('Audio is empty.')
        import numpy as np
        if not np.isfinite(audio).all():
            raise ValueError('Audio contains non-finite samples.')
        record.update(audio_duration_seconds=len(audio)/sr, sample_rate=sr, channels=1,
                      model=config.get('model'), configured_model=config.get('model'), backend='openai-whisper', device='cpu', precision='float32',
                      platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                      packages={name: importlib.metadata.version(name) for name in ['openai-whisper','torch','soundfile','numpy']})
        model_dir = ROOT / 'models/whisper'
        import whisper
        model_name = config.get('model')
        if model_name not in whisper.available_models():
            raise ValueError(f'Unsupported Whisper model: {model_name!r}')
        checkpoint = model_dir / whisper._MODELS[model_name].rsplit('/', 1)[-1]
        record['model'] = checkpoint.stem
        record['checkpoint_file'] = str(checkpoint)
        from .backends.whisper import decoding_settings, transcribe
        record['decode_settings'] = decoding_settings(config)
        if not checkpoint.is_file():
            raise FileNotFoundError('Model not downloaded. See README download command; download is separate from inference timing.')
        logging.info('Hashing model checkpoint for reproducibility')
        h = hashlib.sha256()
        with checkpoint.open('rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                h.update(chunk)
        record['model_sha256'] = h.hexdigest()
        logging.info('Loading Whisper %s and transcribing %.1f seconds of audio on CPU', model_name, record['audio_duration_seconds'])
        raw, load_time, inference_time = transcribe(audio, config, model_dir)
        save(output / 'raw_response.json', raw)
        record.update(status='success', text=raw['text'], language=raw['language'],
                      segments=[{'start': s['start'], 'end': s['end'], 'text': s['text'], 'speaker': None, 'confidence': None} for s in raw['segments']],
                      model_load_seconds=load_time, transcription_seconds=inference_time,
                      rtf=inference_time/record['audio_duration_seconds'])
        bad_segments = [s for s in record['segments'] if not 0 <= s['start'] <= s['end'] <= record['audio_duration_seconds']]
        save(output / 'validation.json', {
            'status': 'needs_human_review' if bad_segments else 'timestamps_within_range',
            'audio_duration_seconds': record['audio_duration_seconds'],
            'out_of_range_segment_count': len(bad_segments),
            'out_of_range_segments': bad_segments,
            'note': 'Timestamp validation is not an accuracy check. Model text is preserved without correction.'
        })
        (output / 'transcript.txt').write_text(raw['text'].strip() + '\n', encoding='utf-8')
        logging.info('Success: transcription %.2fs; RTF %.3f', inference_time, record['rtf'])
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        logging.exception('Run failed')
    finally:
        record['total_run_seconds'] = time.perf_counter() - started
        save(output / 'transcript.json', record)
        print(f'OUTPUT_DIR={output}', flush=True)
        logging.shutdown()
    return 0 if record['status'] == 'success' else 1

if __name__ == '__main__':
    sys.exit(main())
