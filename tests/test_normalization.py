import unittest
from ems_stt.evaluate import normalize, score
from ems_stt.compare_normalization import comparison_row


class NormalizationTests(unittest.TestCase):
    def test_basic_remains_unchanged(self):
        self.assertEqual(normalize('He’s 72-year-old, 1.20 mg.'), 'he’s 72-year-old 1.20 mg')
        self.assertEqual(normalize('a,b'), 'a,b')

    def test_punctuation_and_hyphens_become_boundaries(self):
        self.assertEqual(normalize('“Alert,stable!” (72-year-old); two-inch.', 'punctuation'),
                         'alert stable 72 year old two inch')
        self.assertEqual(score('alert,stable.', 'alert stable', 'punctuation')['wer'], 0)
        self.assertEqual(score('year-old', 'year old', 'punctuation')['wer'], 0)

    def test_clinical_symbols(self):
        self.assertEqual(normalize('No aspirin: 1.20 mg/kg; .5 mg; 6:15; 2/5; 97%; -5; +5; 5–10.', 'punctuation'),
                         'no aspirin 1.20 mg/kg .5 mg 6:15 2/5 97% -5 +5 5-10')
        self.assertGreater(score('not given', 'given', 'punctuation')['wer'], 0)
        self.assertGreater(score('1.20 mg', '120 mg', 'punctuation')['wer'], 0)

    def test_signed_fractional_decimals_and_numeric_commas(self):
        self.assertEqual(normalize('−.5 mg; -.25 mg; -0.5 mg.', 'punctuation'),
                         '-.5 mg -.25 mg -0.5 mg')
        self.assertGreater(score('-.5 mg', '.5 mg', 'punctuation')['wer'], 0)
        self.assertEqual(normalize('1,000 mL, alert,stable.', 'punctuation'),
                         '1,000 ml alert stable')
        # Number-format conversion remains outside punctuation normalization.
        self.assertGreater(score('1,000 mL', '1000 mL', 'punctuation')['wer'], 0)

    def test_apostrophes_are_canonical_but_not_expanded(self):
        self.assertEqual(normalize('“He’s stable,” she said.', 'punctuation'), "he's stable she said")
        self.assertEqual(score('He’s stable.', "he's stable", 'punctuation')['wer'], 0)
        self.assertGreater(score("he's", 'he is', 'punctuation')['wer'], 0)

    def test_numbers_and_repetitions_still_count(self):
        self.assertEqual(score('fifteen', '15', 'punctuation')['substitutions'], 1)
        self.assertEqual(score('no pain', 'no pain no pain', 'punctuation')['insertions'], 2)
        self.assertGreater(score('no pain', 'no pain no pain no pain', 'punctuation')['wer'], 1)

    def test_empty_and_invalid_mode(self):
        self.assertIsNone(score('', 'words', 'punctuation')['wer'])
        self.assertEqual(score('word', '', 'punctuation')['deletions'], 1)
        with self.assertRaises(ValueError): normalize('text', 'unknown')

    def test_comparison_checks_sources_and_denominators(self):
        common = {'audio_id': 'sample', 'model': 'small', 'run_id': 'run',
                  'input_sha256': 'audio', 'reference_sha256': 'ref',
                  'hypothesis_sha256': 'hyp', 'reference_version': 'v1', 'status': 'evaluated'}
        basic = dict(common, wer_percent=50, reference_words=2, substitutions=1, deletions=0, insertions=0)
        punctuation = dict(common, wer_percent=0, reference_words=3, substitutions=0, deletions=0, insertions=0)
        row = comparison_row(basic, punctuation)
        self.assertEqual(row['change_percentage_points'], -50)
        self.assertEqual(row['basic_reference_words'], 2)
        self.assertEqual(row['punctuation_reference_words'], 3)
        with self.assertRaises(ValueError): comparison_row(basic, dict(punctuation, reference_sha256='changed'))
        row = comparison_row(dict(basic, status='reference_scope_unconfirmed'), punctuation)
        self.assertIsNone(row['change_percentage_points'])


    def test_cli_uses_selected_rule_and_saves_separate_snapshots(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from ems_stt import evaluate as app
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'audio').mkdir(); (root/'refs').mkdir(); (root/'outputs').mkdir()
            audio = root/'audio/test.wav'; audio.write_bytes(b'unchanged audio')
            reference = root/'refs/test.txt'; reference.write_text('alert,stable')
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            (root/'outputs/run.json').write_text(json.dumps({'status':'success','input_sha256':digest,
                'model':'small','run_id':'run','text':'alert stable'}))
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps({'items':[{'audio_id':'test','audio_path':'audio/test.wav',
                'input_sha256':digest,'hypothesis':'outputs/run.json','reference':'refs/test.txt',
                'reference_version':'v1','reviewed':True,'reviewer':'test','review_method':'fixture',
                'reference_scope':'confirmed'}]}))
            target = root/'new_evaluation'
            with patch.object(app,'ROOT',root), patch('sys.argv',['evaluate','--manifest',str(manifest),
                    '--normalization','punctuation','--output-dir',str(target)]):
                self.assertEqual(app.main(),0)
                data=json.loads((target/'metrics.json').read_text())
                self.assertEqual(data['normalization_mode'],'punctuation')
                self.assertEqual(data['items'][0]['wer'],0)
                self.assertEqual((target/'test_reference_normalized.txt').read_text(),'alert stable\n')
                self.assertEqual((target/'test_hypothesis_normalized.txt').read_text(),'alert stable\n')
                self.assertEqual(reference.read_text(),'alert,stable')
                self.assertEqual(json.loads((root/'outputs/run.json').read_text())['text'],'alert stable')
                with self.assertRaises(FileExistsError): app.main()

if __name__ == '__main__':
    unittest.main()
