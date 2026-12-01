import unittest
from ems_stt.evaluate import normalize, score, read_reference

class EvaluationTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(score('Hello world.', 'hello world')['wer'], 0)
    def test_known_errors(self):
        for hyp, field in [('a x c','substitutions'),('a c','deletions'),('a b c d','insertions')]:
            r=score('a b c',hyp)
            self.assertEqual(r[field],1)
            self.assertAlmostEqual(r['wer'],1/3)
    def test_empty_reference(self):
        r=score('', 'invented words');self.assertIsNone(r['wer']);self.assertEqual(r['insertions'],2)
    def test_empty_hypothesis(self):
        self.assertEqual(score('a b','')['wer'],1)
    def test_clinical_tokens(self):
        self.assertEqual(normalize('No aspirin. 1.20 mg, 94%.'),'no aspirin 1.20 mg 94%')
        self.assertGreater(score('not given','given')['wer'],0)

    def test_number_spelling_is_not_silently_normalized(self):
        self.assertEqual(score('fifteen', '15')['substitutions'], 1)

    def test_docx_body_text_and_tracked_change_rejection(self):
        import tempfile
        from pathlib import Path
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'reference.docx'
            xml = '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>No </w:t></w:r><w:r><w:t>aspirin.</w:t></w:r></w:p><w:p><w:r><w:t>1.20 mg</w:t></w:r></w:p></w:body></w:document>'
            with ZipFile(path, 'w') as archive:
                archive.writestr('word/document.xml', xml)
            self.assertEqual(read_reference(path), 'No aspirin.\n1.20 mg')
            with ZipFile(path, 'w') as archive:
                archive.writestr('word/document.xml', xml.replace('<w:body>', '<w:body><w:ins/>'))
            with self.assertRaises(ValueError): read_reference(path)

    def test_scope_gate_and_reference_hash_in_real_evaluation(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from ems_stt import evaluate as app
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'audio').mkdir(); (root/'references').mkdir(); (root/'outputs').mkdir()
            (root/'audio/a.wav').write_bytes(b'audio fixture')
            audio_hash = hashlib.sha256(b'audio fixture').hexdigest()
            ref = root/'references/ref.txt'; ref.write_text('a b')
            (root/'outputs/hyp.json').write_text(json.dumps({'status':'success','input_sha256':audio_hash,'model':'large-v3-turbo','run_id':'test','text':'a c'}))
            item = {'audio_id':'test','audio_path':'audio/a.wav','input_sha256':audio_hash,
                    'hypothesis':'outputs/hyp.json','reference':'references/ref.txt',
                    'reference_version':'v1','reviewed':True,'reviewer':'test teacher',
                    'review_method':'provided transcript', 'reference_scope':'unconfirmed',
                    'reference_sha256':hashlib.sha256(ref.read_bytes()).hexdigest()}
            manifest=root/'manifest.json'
            with patch.object(app,'ROOT',root), patch('sys.argv',['evaluate','--manifest',str(manifest)]):
                manifest.write_text(json.dumps({'items':[item]}))
                self.assertEqual(app.main(),2)
                row=json.loads(next((root/'results/evaluations').rglob('metrics.json')).read_text())['items'][0]
                self.assertIsNone(row['wer'])
                self.assertEqual(row['full_document_wer'],0.5)
                self.assertTrue((root/'results/evaluations/whisper_turbo').is_dir())
                item['reference_scope']='confirmed';manifest.write_text(json.dumps({'items':[item]}))
                self.assertEqual(app.main(),0)
                rows=[json.loads(p.read_text())['items'][0] for p in (root/'results/evaluations').rglob('metrics.json')]
                self.assertTrue(any(r.get('wer_percent')==50.0 for r in rows))
                ref.write_text('changed reference')
                self.assertEqual(app.main(),2)
                rows=[json.loads(p.read_text())['items'][0] for p in (root/'results/evaluations').rglob('metrics.json')]
                self.assertTrue(any(r['status']=='evaluation_failed' for r in rows))

    def test_model_group_uses_recorded_model(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from ems_stt import evaluate as app
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'small.json').write_text(json.dumps({'model':'small'}))
            (root/'turbo.json').write_text(json.dumps({'model':'large-v3-turbo'}))
            small = {'hypothesis':'small.json'}
            turbo = {'hypothesis':'turbo.json'}
            with patch.object(app,'ROOT',root):
                self.assertEqual(app.evaluation_group([small]),'whisper_small')
                self.assertEqual(app.evaluation_group([turbo]),'whisper_turbo')
                self.assertEqual(app.evaluation_group([small,turbo]),'mixed_models')
                self.assertEqual(app.evaluation_group([{'hypothesis':'missing.json'}]),'unknown_model')

if __name__=='__main__': unittest.main()
