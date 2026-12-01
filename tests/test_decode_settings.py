import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
from ems_stt.backends import whisper as backend
from ems_stt.repetition_experiment import repetition_metrics


class DecodeSettingsTests(unittest.TestCase):
    def config(self, **extra):
        return dict(model='turbo', language=None, threads=4, **extra)

    def test_original_defaults_are_retained(self):
        options=backend.decoding_settings(self.config())
        self.assertEqual(options['temperature'],0.0)
        self.assertTrue(options['condition_on_previous_text'])
        self.assertFalse(options['fp16'])

    def test_custom_options_reach_the_model(self):
        config=self.config(temperature=[0.,.2,.4],condition_on_previous_text=False)
        model=MagicMock()
        model.transcribe.return_value={'text':'test'}
        with patch.object(backend.whisper,'load_model',return_value=model), patch.object(backend.torch,'set_num_threads'):
            raw,_,_=backend.transcribe([0.0],config,Path('/tmp/test-models'))
        self.assertEqual(raw,{'text':'test'})
        options=model.transcribe.call_args.kwargs
        self.assertEqual(options['temperature'],(0.,.2,.4))
        self.assertFalse(options['condition_on_previous_text'])
        self.assertEqual(options,backend.decoding_settings(config))

    def test_invalid_settings_fail_before_loading(self):
        for temperature in ([],True,'0',-1,2,[0,float('nan')]):
            with self.subTest(temperature=temperature):
                with patch.object(backend.whisper,'load_model') as load:
                    with self.assertRaises(ValueError):
                        backend.transcribe([0.0],self.config(temperature=temperature),Path('/tmp/test-models'))
                    load.assert_not_called()
        with self.assertRaises(ValueError):
            backend.decoding_settings(self.config(condition_on_previous_text='False'))

    def test_repetition_metrics_do_not_remove_text(self):
        text='We have a question. We have a question. We have a question.'
        metrics=repetition_metrics(text)
        self.assertEqual(metrics['max_consecutive_sentence_count'],3)
        self.assertEqual(metrics['question_phrase_count'],3)
        self.assertEqual(repetition_metrics('Patient is stable. We have a question.')['max_consecutive_sentence_count'],1)

    def test_cli_records_actual_custom_decode_settings(self):
        import json
        import tempfile
        import numpy as np
        import soundfile as sf
        from ems_stt import __main__ as app
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            audio=root/'input.wav'
            sf.write(audio,np.zeros(1600,dtype=np.float32),16000)
            weights=root/'models/whisper'
            weights.mkdir(parents=True)
            (weights/'large-v3-turbo.pt').write_bytes(b'mocked weights')
            config=self.config(condition_on_previous_text=False,profile='no_previous_text')
            path=root/'config.json'
            path.write_text(json.dumps(config))
            raw=dict(text='Test.',language='en',segments=[dict(start=0.,end=.1,text='Test.')])
            with patch.object(app,'ROOT',root),patch.object(backend,'transcribe',return_value=(raw,1.,.05)),patch('sys.argv',
                    ['ems_stt','--audio',str(audio),'--config',str(path),'--audio-id','test']):
                self.assertEqual(app.main(),0)
            result=json.loads(next((root/'outputs').rglob('transcript.json')).read_text())
            self.assertEqual(result['decode_settings'],backend.decoding_settings(config))
            self.assertFalse(result['decode_settings']['condition_on_previous_text'])
            self.assertEqual(result['profile'],'no_previous_text')
            self.assertTrue((root/'outputs/whisper_turbo/no_previous_text/test').is_dir())
