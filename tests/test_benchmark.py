import unittest
from ems_stt.benchmark import aggregate, validate_sources


class TimingTests(unittest.TestCase):
    def rows(self):
        return [dict(model='small', audio_id=audio, repeat=i+1,
                     transcription_seconds=t, audio_duration_seconds=60)
                for audio, times in [('a',[1,2,30]),('b',[3,4,5])]
                for i,t in enumerate(times)]

    def test_median_then_mean(self):
        rows, models = aggregate(self.rows(), 3)
        self.assertEqual([r['median_seconds'] for r in rows], [2,4])
        self.assertEqual(models[0]['mean_of_recording_medians_seconds'], 3)
        self.assertAlmostEqual(models[0]['mean_median_rtf'], .05)
        self.assertEqual(rows[0]['max_seconds'], 30)

    def test_reject_invalid_trials(self):
        with self.assertRaises(ValueError):
            aggregate(self.rows()[:-1], 3)
        rows = self.rows()
        rows[0]['repeat'] = 2
        with self.assertRaises(ValueError):
            aggregate(rows, 3)
        rows = self.rows()
        rows[0]['transcription_seconds'] = float('nan')
        with self.assertRaises(ValueError):
            aggregate(rows, 3)

    def test_missing_model_recording_is_rejected(self):
        small = self.rows()
        turbo = [dict(r, model='turbo') for r in small if r['audio_id'] == 'a']
        with self.assertRaises(ValueError):
            aggregate(small + turbo, 3)
        with self.assertRaises(ValueError):
            aggregate(turbo, 3, expected_audio_ids=['a', 'b'])
        with self.assertRaises(ValueError):
            aggregate([], 3)

    def test_source_identity_and_shared_order(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from ems_stt import benchmark
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root/'a.wav', root/'b.wav'
            a.write_bytes(b'audio a')
            b.write_bytes(b'audio b')
            items = [dict(audio_id=p.stem, audio_path=p.name,
                          input_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (a,b)]
            with patch.object(benchmark, 'ROOT', root):
                self.assertEqual(validate_sources({'turbo':items, 'small':list(reversed(items))}), items)
                variants = [items[:1], [items[0], items[0]],
                            [items[0], dict(items[1], input_sha256='different')],
                            [items[0], dict(items[1], audio_path='a.wav')], []]
                for other in variants:
                    with self.assertRaises(ValueError):
                        validate_sources({'turbo':items, 'small':other})
                a.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    validate_sources({'turbo':items, 'small':items})


class ConfiguredWorkerTests(unittest.TestCase):
    def test_worker_uses_frozen_profile_for_warmup_and_trials(self):
        import tempfile
        import hashlib
        from pathlib import Path
        from unittest.mock import patch, MagicMock
        import numpy as np
        import soundfile as sf
        from ems_stt import benchmark
        from ems_stt.backends import whisper as backend
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / 'run'
            dest.mkdir()
            weights = root / 'models/whisper'
            weights.mkdir(parents=True)
            checkpoint = weights / 'test.pt'
            checkpoint.write_bytes(b'mocked weights')
            sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            audio = root / 'test.wav'
            sf.write(audio, np.zeros(1600, dtype=np.float32), 16000)
            config = dict(model='turbo', language=None, threads=4,
                          condition_on_previous_text=False, profile='no_previous_text')
            benchmark.save(dest / 'configs.json', dict(turbo=config))
            benchmark.save(dest / 'sources.json', [dict(audio_id='test', audio_path='test.wav',
                           input_sha256=benchmark.digest(audio))])
            model = MagicMock()
            model.transcribe.return_value = dict(text='Test.', segments=[])
            with patch.object(benchmark, 'ROOT', root), \
                 patch.dict(backend.whisper._MODELS, dict(turbo=f'https://test/{sha}/test.pt')), \
                 patch.object(backend.whisper, 'load_model', return_value=model), \
                 patch.object(backend.torch, 'set_num_threads'):
                benchmark.worker('turbo', dest, 1)
            self.assertEqual(model.transcribe.call_count, 2)
            for call in model.transcribe.call_args_list:
                self.assertFalse(call.kwargs['condition_on_previous_text'])
                self.assertEqual(call.kwargs['temperature'], 0.)
            metadata = benchmark.read(dest / 'turbo_metadata.json')
            self.assertEqual(metadata['config'], config)
            self.assertFalse(metadata['options']['condition_on_previous_text'])
            self.assertTrue((dest / 'turbo_trials.json').is_file())
