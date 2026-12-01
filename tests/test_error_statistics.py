import copy
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ems_stt import error_statistics as app
from ems_stt.error_statistics import summarize, load_counts


class ErrorStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = {}
        rule = 'ems_numeric_v1 test fixture'
        for model in app.MODELS:
            directory = self.root/model
            directory.mkdir()
            items = []
            for i in range(2):
                aid = f'audio_{i}'
                (directory/f'{aid}_reference_normalized.txt').write_text('one two')
                (directory/f'{aid}_hypothesis_normalized.txt').write_text('one two extra')
                items.append(dict(audio_id=aid, status='evaluated', reference_scope='confirmed',
                                  insertions=1, substitutions=0, deletions=0, reference_words=2,
                                  wer=.5, input_sha256=f'audio hash {i}', reference_sha256='reference hash'))
            app.save(directory/'metrics.json', dict(normalization_mode='numeric', normalization=rule,
                     model_group=model, items=items))
            self.models[model] = dict(metrics=f'{model}/metrics.json', profile='test', scoring_rule=rule)
        self.selection_path = self.root/'selection.json'
        app.save(self.selection_path, dict(normalization_mode='numeric', models=self.models))

    def test_sample_sd_includes_zero_and_median_for_even_n(self):
        rows = [dict(model=model, profile='test', audio_id=str(i), insertions=v,
                     substitutions=v, deletions=v)
                for model in ('whisper_turbo', 'whisper_small')
                for i,v in enumerate((0, 2, 4, 6))]
        result = summarize(rows)
        self.assertEqual(len(result), 6)
        for stat in result:
            self.assertEqual(stat['n'], 4)
            self.assertEqual(stat['avg'], 3)
            self.assertEqual(stat['median'], 3)
            self.assertAlmostEqual(stat['sd'], math.sqrt(20/3))
        with self.assertRaises(ValueError):
            summarize(rows + [rows[0]])

    def test_selected_counts_match_saved_alignment(self):
        with patch.object(app, 'ROOT', self.root):
            selection, rows, sources = load_counts(self.selection_path)
        self.assertEqual(selection['normalization_mode'], 'numeric')
        self.assertEqual(len(rows), 4)
        self.assertEqual(set(sources), {'whisper_turbo', 'whisper_small'})
        stats = summarize(rows)
        self.assertTrue(all(r['n'] == 2 for r in stats))
        self.assertTrue(all(r['sd'] == 0 for r in stats))

    def test_mismatched_reference_is_rejected(self):
        original = app.read
        def changed(path):
            data = copy.deepcopy(original(path))
            if 'whisper_small' in str(path) and path.name == 'metrics.json':
                data['items'][0]['reference_sha256'] = 'different reference'
            return data
        with patch.object(app, 'ROOT', self.root), patch.object(app, 'read', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'matching recordings'):
                load_counts(self.selection_path)
