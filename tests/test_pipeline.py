import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ems_stt import __main__ as app

class PipelineTests(unittest.TestCase):
    def test_missing_and_corrupt_audio_have_distinct_failed_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / 'config.json'
            config.write_text('{}')
            missing = root / 'missing.wav'
            corrupt = root / 'corrupt.wav'
            corrupt.write_text('not a WAV')
            with patch.object(app, 'ROOT', root):
                for source in (missing, corrupt):
                    with patch('sys.argv', ['ems_stt', '--audio', str(source), '--config', str(config)]):
                        self.assertEqual(app.main(), 1)
            runs = [p.parent for p in (root / 'outputs').rglob('transcript.json')]
            self.assertEqual(len(runs), 2)
            for run in runs:
                result = json.loads((run / 'transcript.json').read_text())
                self.assertEqual(result['status'], 'failed')
                self.assertIsNone(result['text'])
                self.assertTrue(result['error'])
                self.assertFalse((run / 'transcript.txt').exists())

    def test_model_selection_labels_and_unique_outputs(self):
        import hashlib
        import numpy as np
        import soundfile as sf
        from ems_stt.backends import whisper as backend
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / 'input.wav'
            sf.write(wav, np.zeros(1600, dtype=np.float32), 16000)
            models = root / 'models/whisper'
            models.mkdir(parents=True)
            weights = {'small': b'small weights', 'large-v3-turbo': b'turbo weights'}
            for name, data in weights.items():
                (models / (name + '.pt')).write_bytes(data)
            config = root / 'config.json'
            raw = {'text': ' Test.', 'language': 'en',
                   'segments': [{'start': 0.0, 'end': 0.1, 'text': ' Test.'}]}
            with patch.object(app, 'ROOT', root), patch.object(backend, 'transcribe', return_value=(raw, 1.0, 0.05)) as call:
                for model in ('small', 'turbo', 'small'):
                    config.write_text(json.dumps({'model': model, 'language': None, 'threads': 4}))
                    with patch('sys.argv', ['ems_stt', '--audio', str(wav), '--config', str(config), '--audio-id', 'sample_01']):
                        self.assertEqual(app.main(), 0)
                    self.assertEqual(call.call_args.args[1]['model'], model)
            runs = [p.parent for p in (root / 'outputs').rglob('transcript.json')]
            self.assertEqual(len(runs), 3)
            for run in runs:
                result = json.loads((run / 'transcript.json').read_text())
                self.assertEqual(result['status'], 'success')
                alias = result['configured_model']
                expected = 'large-v3-turbo' if alias == 'turbo' else 'small'
                self.assertEqual(result['model'], expected)
                self.assertEqual(result['model_sha256'], hashlib.sha256(weights[expected]).hexdigest())
                self.assertEqual(run.parent.name, 'sample_01')
                self.assertEqual(run.parent.parent.name, 'baseline')
                self.assertEqual(run.parent.parent.parent.name, f'whisper_{alias}')
                self.assertEqual((run / 'transcript.txt').read_text(), 'Test.\n')

if __name__ == '__main__':
    unittest.main()
