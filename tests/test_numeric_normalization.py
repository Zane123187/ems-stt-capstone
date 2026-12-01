import unittest
from ems_stt.evaluate import normalize, score, error_details
from ems_stt.normalize_numbers import normalize_numbers_with_changes


class NumericNormalizationTests(unittest.TestCase):
    def test_equivalent_cardinals(self):
        for words, digits in [('five','5'),('seventy-two','72'),
                              ('one hundred and ten','110'),('two hundred five','205'),
                              ('one thousand five hundred','1,500'),
                              ('one million two hundred thousand and five','1200005')]:
            with self.subTest(words=words):
                self.assertEqual(score(words,digits,'numeric')['wer'],0)
        self.assertEqual(score('five','5','punctuation')['substitutions'],1)

    def test_decimals_signs_and_percent(self):
        for words,digits in [('one point two zero','1.20'),('point five','.5'),
                             ('minus point five','-.5'),('negative five','-5'),
                             ('plus five','+5'),('ninety four percent','94%')]:
            with self.subTest(words=words):
                self.assertEqual(score(words,digits,'numeric')['wer'],0)

    def test_real_differences_remain_errors(self):
        for ref,hyp in [('fifteen','fifty'),('1.20 mg','120 mg'),('-.5 mg','.5 mg'),
                        ('no aspirin','aspirin'),('5 mg','5 mcg'),('94%','94'),
                        ('no pain','no pain no pain'),('four five','45'),
                        ('one twenty','120'),('six fifteen','6:15'),('one thousand two million','1002 million'),
                        ("we're ready",'we are ready'),('007','7')]:
            with self.subTest(ref=ref,hyp=hyp):
                self.assertGreater(score(ref,hyp,'numeric')['wer'],0)

    def test_audit_and_idempotence(self):
        result,changes=normalize_numbers_with_changes('two hundred and five mg 94%')
        self.assertEqual(result,'205 mg 94 percent')
        self.assertEqual(changes[0]['before'],'two hundred and five')
        self.assertEqual(changes[0]['after'],'205')
        self.assertEqual(changes[0]['input_token_end'],4)
        for text in ['seventy-two year-old', 'minus point five mg', '94%',
                     'one thousand and five', 'one twenty', 'SpO2 is 94%']:
            value=normalize(text,'numeric')
            self.assertEqual(normalize(value,'numeric'),value)

    def test_error_table_counts_match_metric(self):
        examples=[('a b c','a x c'),('a b c','a c'),('a b c','a b c x'),
                  ('five mg no aspirin','5 mg aspirin'),('','extra words')]
        for ref,hyp in examples:
            metric=score(ref,hyp,'numeric')
            errors=error_details(ref,hyp,'numeric')
            for field in ['substitutions','deletions','insertions']:
                self.assertEqual(sum(e[field] for e in errors),metric[field])

    def test_cli_saves_number_changes_and_readable_errors(self):
        import csv
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from ems_stt import evaluate as app
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'a.wav').write_bytes(b'audio')
            h=hashlib.sha256(b'audio').hexdigest()
            (root/'reference.txt').write_text('five mg no aspirin')
            (root/'hypothesis.json').write_text(json.dumps(dict(status='success',input_sha256=h,
                model='small',run_id='r1',text='5 mg aspirin')))
            manifest=root/'selection.json'
            manifest.write_text(json.dumps(dict(items=[dict(audio_id='test',audio_path='a.wav',
                input_sha256=h,hypothesis='hypothesis.json',reference='reference.txt',reference_version='v1',
                reviewed=True,reviewer='fixture',review_method='fixture',reference_scope='confirmed')])))
            dest=root/'evaluation'
            with patch.object(app,'ROOT',root),patch('sys.argv',['evaluate','--manifest',str(manifest),
                    '--normalization','numeric','--output-dir',str(dest)]):
                self.assertEqual(app.main(),0)
            row=json.loads((dest/'metrics.json').read_text())['items'][0]
            self.assertEqual(row['substitutions'],0)
            self.assertEqual(row['deletions'],1)
            self.assertAlmostEqual(row['wer'],.25)
            self.assertTrue((dest/'test_errors.md').is_file())
            with (dest/'test_numeric_changes.csv').open() as stream:
                changes=list(csv.DictReader(stream))
            self.assertEqual(changes[0]['before'],'five')
            self.assertEqual((dest/'test_reference_normalized.txt').read_text(),'5 mg no aspirin\n')
            self.assertEqual((root/'reference.txt').read_text(),'five mg no aspirin')
