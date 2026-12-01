import argparse
import csv
import hashlib
import json
import re
import uuid
import unicodedata
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from datetime import datetime, timezone
from pathlib import Path
import jiwer
from .normalize_numbers import normalize_numbers, normalize_numbers_with_changes

ROOT = Path(__file__).resolve().parents[2]

def read_reference(path):
    """Read UTF-8 TXT or DOCX body paragraphs without changing the source."""
    if path.suffix.lower() == '.txt':
        return path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() != '.docx':
        raise ValueError('Reference must be a UTF-8 .txt or .docx file.')
    with ZipFile(path) as archive:
        document = ET.fromstring(archive.read('word/document.xml'))
    ns = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    if any(True for _ in document.iter(ns + 'ins')) or any(True for _ in document.iter(ns + 'del')):
        raise ValueError('Reference contains tracked changes; provide a resolved reference first.')
    body = document.find(ns + 'body')
    if body is None:
        raise ValueError('DOCX has no document body.')
    paragraphs = []
    for paragraph in body.iter(ns + 'p'):
        parts = []
        for node in paragraph.iter():
            if node.tag == ns + 't':
                parts.append(node.text or '')
            elif node.tag in (ns + 'tab', ns + 'br', ns + 'cr'):
                parts.append(' ')
        text = ''.join(parts).strip()
        if text:
            paragraphs.append(text)
    return '\n'.join(paragraphs)

def normalize_basic(text):
    # Retain apostrophes, decimal points, fractions, hyphens, and unit symbols.
    text = re.sub(r"[.,;:!?]+(?=\s|$)", "", text.lower())
    text = re.sub(r'["“”()\[\]{}]', '', text)
    return ' '.join(text.split())

NORMALIZATION_RULES = {
    'numeric': 'ems_numeric_v1: punctuation_v2 plus standard English cardinals/decimals, numeric comma grouping and percent formatting; preserve signs, negation and repeated speech; no shorthand or unit inference',
    'basic': 'ems_basic_v1: lowercase/whitespace/boundary punctuation; no number conversion',
    'punctuation': 'ems_punctuation_v2: lowercase; punctuation to spaces; canonical apostrophes/dashes; preserve internal apostrophes, numeric separators (including commas), ratios, percent and signs; no number conversion',
}

def normalize_punctuation(text):
    """Ignore formatting punctuation while retaining meaningful numeric symbols."""
    text = text.lower().translate(str.maketrans({
        '’': "'", '‘': "'", 'ʼ': "'", '‐': '-', '‑': '-',
        '‒': '-', '–': '-', '—': '-', '−': '-',
    }))
    output = []
    for index, char in enumerate(text):
        before = text[index-1] if index else ''
        after = text[index+1] if index+1 < len(text) else ''
        preserve = (
            char == '%'
            or (char == "'" and before.isalpha() and after.isalpha())
            or (char in '.,:' and before.isdigit() and after.isdigit())
            or (char == '.' and after.isdigit() and (not before or before.isspace() or before in '(+-'))
            or (char == '/' and before.isalnum() and after.isalnum())
            or (char == '-'
                and (after.isdigit() or (after == '.' and text[index+2:index+3].isdigit()))
                and (before.isdigit() or not before or not before.isalnum()))
        )
        output.append(' ' if unicodedata.category(char).startswith('P') and not preserve else char)
    return ' '.join(''.join(output).split())

def normalize(text, mode='basic'):
    if mode == 'basic':
        return normalize_basic(text)
    if mode == 'punctuation':
        return normalize_punctuation(text)
    if mode == 'numeric':
        return normalize_numbers(normalize_punctuation(text))
    raise ValueError(f'Unknown normalization rule: {mode}')

def score(reference, hypothesis, normalization="basic"):
    ref, hyp = normalize(reference, normalization), normalize(hypothesis, normalization)
    if not ref:
        return {'status': 'empty_reference', 'wer': None, 'reference_words': 0,
                'insertions': len(hyp.split()), 'substitutions': 0, 'deletions': 0,
                'alignment': 'Empty reference: report generated words separately.'}
    result = jiwer.process_words(ref, hyp)
    alignment = re.sub(r'^(?:mer|wil|wip)=.*\n?', '',
                       jiwer.visualize_alignment(result, line_width=100), flags=re.MULTILINE)
    return {'status':'evaluated', 'wer':result.wer,
            'reference_words':result.hits+result.substitutions+result.deletions,
            'substitutions':result.substitutions, 'deletions':result.deletions,
            'insertions':result.insertions, 'alignment':alignment}

def error_details(reference, hypothesis, normalization='basic'):
    """Return error chunks with counts matching jiwer's chosen minimum-edit alignment."""
    ref, hyp = normalize(reference, normalization), normalize(hypothesis, normalization)
    result = jiwer.process_words(ref, hyp)
    rows = []
    for chunk in result.alignments[0]:
        if chunk.type == 'equal':
            continue
        rs, re_, hs, he = chunk.ref_start_idx, chunk.ref_end_idx, chunk.hyp_start_idx, chunk.hyp_end_idx
        rows.append(dict(error_id=len(rows)+1, type=chunk.type,
            reference=' '.join(result.references[0][rs:re_]),
            hypothesis=' '.join(result.hypotheses[0][hs:he]),
            substitutions=re_-rs if chunk.type=='substitute' else 0,
            deletions=re_-rs if chunk.type=='delete' else 0,
            insertions=he-hs if chunk.type=='insert' else 0,
            reference_token_start=rs, reference_token_end=re_,
            hypothesis_token_start=hs, hypothesis_token_end=he,
            reference_context=' '.join(result.references[0][max(0,rs-5):re_+5]),
            hypothesis_context=' '.join(result.hypotheses[0][max(0,hs-5):he+5])))
    return rows


def write_error_details(dest, audio_id, reference, hypothesis, normalization):
    rows = error_details(reference, hypothesis, normalization)
    columns=['error_id','type','reference','hypothesis','substitutions','deletions','insertions',
             'reference_token_start','reference_token_end','hypothesis_token_start','hypothesis_token_end',
             'reference_context','hypothesis_context']
    with (dest/f'{audio_id}_errors.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    lines=[f'# {audio_id}: error review','',f'Scoring mode: `{normalization}`.', '',
           'REF = reference; HYP = model prediction. Each row is an error chunk, not necessarily one word. S/D/I are word counts. Empty text is shown as —.',
           'Token positions in the CSV refer to the normalized text (zero-based, end exclusive). Alignment is one minimum-edit solution; S/D/I assignments can change when text is normalized.', '',
           '| # | Type | REF | HYP | S | D | I |', '|---|---|---|---|---:|---:|---:|']
    def cell(text):
        return (text or '—').replace('|',chr(92)+'|').replace('\n',' ')
    for row in rows:
        lines.append(f"| {row['error_id']} | {row['type']} | {cell(row['reference'])} | {cell(row['hypothesis'])} | {row['substitutions']} | {row['deletions']} | {row['insertions']} |")
    if not rows:
        lines.append('| — | No word errors | | | 0 | 0 | 0 |')
    (dest/f'{audio_id}_errors.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if normalization=='numeric':
        changes=[]
        for side,text in [('reference',reference),('hypothesis',hypothesis)]:
            _, edits=normalize_numbers_with_changes(normalize_punctuation(text))
            changes.extend(dict(side=side,**edit) for edit in edits)
        with (dest/f'{audio_id}_numeric_changes.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=['side','input_token_start','input_token_end','before','after'])
            writer.writeheader();writer.writerows(changes)


def evaluation_group(items):
    """Group by the model recorded in the selected outputs, not manifest name."""
    models = set()
    for item in items:
        try:
            run = json.loads((ROOT / item['hypothesis']).read_text())
            model = run.get('model')
            if isinstance(model, str) and model:
                models.add(model)
        except (OSError, ValueError, KeyError):
            continue
    if not models:
        return 'unknown_model'
    if len(models) > 1:
        return 'mixed_models'
    model = next(iter(models))
    if model in ('large-v3-turbo', 'turbo'):
        return 'whisper_turbo'
    return 'whisper_' + re.sub(r'[^A-Za-z0-9_-]+', '_', model)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audio-id', action='append', help='Score only this recording ID; repeat to select several.')
    parser.add_argument('--manifest',type=Path,default=ROOT/'references/manifests/whisper_turbo.json')
    parser.add_argument('--normalization', choices=list(NORMALIZATION_RULES), default='basic')
    parser.add_argument('--output-dir', type=Path, help='Optional new result directory; must not already exist.')
    args=parser.parse_args()
    items=json.loads(args.manifest.read_text())['items']
    if args.audio_id:
        unknown = set(args.audio_id) - {i['audio_id'] for i in items}
        if unknown:
            parser.error('Unknown audio ID(s): ' + ', '.join(sorted(unknown)))
        items = [i for i in items if i['audio_id'] in args.audio_id]
    group = evaluation_group(items)
    dest=args.output_dir or ROOT/'results/evaluations'/group/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]+'__'+args.normalization)
    dest.mkdir(parents=True,exist_ok=False)
    rows=[]
    for item in items:
        row={'audio_id':item['audio_id'],'status':'pending_reference','wer':None}
        try:
            hypothesis=ROOT/item['hypothesis']
            r=json.loads(hypothesis.read_text())
            if r['status']!='success':
                row.update(status='model_failed',error=r.get('error'))
            elif not item.get('reviewed') or not item.get('reviewer') or not item.get('review_method'):
                row['reason']='An approved reference source has not been recorded.'
            elif r['input_sha256']!=item['input_sha256']:
                raise ValueError('Reference audio hash does not match model input.')
            elif hashlib.sha256((ROOT/item['audio_path']).read_bytes()).hexdigest()!=item['input_sha256']:
                raise ValueError('Audio has changed since the reference manifest was prepared.')
            else:
                ref_path=ROOT/item['reference']
                if ref_path.resolve()==hypothesis.resolve() or ref_path.resolve().is_relative_to((ROOT/'outputs').resolve()):
                    raise ValueError('Reference must be an independent human-reviewed file, not a model output.')
                ref = read_reference(ref_path)
                source_hash = hashlib.sha256(ref_path.read_bytes()).hexdigest()
                if item.get('reference_sha256') and item['reference_sha256'] != source_hash:
                    raise ValueError('Reference changed: update the reference version and approved hash first.')
                (dest/(item['audio_id']+'_reference_used.txt')).write_text(ref + '\n', encoding='utf-8')
                metrics=score(ref,r['text'],args.normalization)
                (dest/(item['audio_id']+'_reference_normalized.txt')).write_text(normalize(ref,args.normalization)+'\n',encoding='utf-8')
                (dest/(item['audio_id']+'_hypothesis_normalized.txt')).write_text(normalize(r['text'],args.normalization)+'\n',encoding='utf-8')
                (dest/(item['audio_id']+'_alignment.txt')).write_text(metrics.pop('alignment'),encoding='utf-8')
                write_error_details(dest,item['audio_id'],ref,r['text'],args.normalization)
                row.update(metrics,model=r['model'],run_id=r['run_id'],reference_version=item['reference_version'],
                           reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
                           hypothesis_sha256=hashlib.sha256(hypothesis.read_bytes()).hexdigest(),
                           reference_path=item['reference'], hypothesis_path=item['hypothesis'],
                           reviewer=item['reviewer'], review_method=item['review_method'],
                           reference_scope=item.get('reference_scope', 'confirmed'),
                           input_sha256=item['input_sha256'])
                row['wer_percent'] = None if row['wer'] is None else 100 * row['wer']
                if row['reference_scope'] != 'confirmed':
                    row['full_document_wer'] = row['wer']
                    row['full_document_wer_percent'] = row['wer_percent']
                    row['wer'] = row['wer_percent'] = None
                    row['status'] = 'reference_scope_unconfirmed'
                    row['reason'] = item.get('scope_note', 'Reference coverage must match the audio before reporting WER.')
        except Exception as exc:
            row.update(status='evaluation_failed',error=str(exc))
        rows.append(row)
    result={'model_group': group, 'manifest_path': str(args.manifest.resolve()),
            'normalization': NORMALIZATION_RULES[args.normalization], 'normalization_mode':args.normalization,
            'jiwer_version':__import__('importlib.metadata',fromlist=['version']).version('jiwer'),'items':rows}
    (dest/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    columns=['audio_id','model','status','wer','wer_percent','full_document_wer_percent','reference_words','substitutions','deletions','insertions','reference_scope','reference_path','hypothesis_path']
    with (dest/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print('Audio ID        WER          S     D     I    Reference words    Status')
    for row in rows:
        value = f"{row['wer_percent']:.2f}%" if row.get('wer_percent') is not None else 'not final'
        print(f"{row['audio_id']:<15} {value:<10} {row.get('substitutions', '-'):>5} {row.get('deletions', '-'):>5} {row.get('insertions', '-'):>5} {row.get('reference_words', '-'):>18}    {row['status']}")
        if row.get('full_document_wer_percent') is not None:
            print(f"  Full-document diagnostic only: {row['full_document_wer_percent']:.2f}%; not valid audio-matched WER.")
    summary = ['# WER evaluation', '', 'Scoring rule: `'+NORMALIZATION_RULES[args.normalization].split(':')[0]+'`.', '', '| Audio ID | Model | WER | Status | S | D | I | Reference words |', '|---|---|---:|---|---:|---:|---:|---:|']
    for row in rows:
        value = f"{row['wer_percent']:.2f}%" if row.get('wer_percent') is not None else 'Pending matching reference'
        summary.append(f"| {row['audio_id']} | {row.get('model', '')} | {value} | {row['status']} | {row.get('substitutions','')} | {row.get('deletions','')} | {row.get('insertions','')} | {row.get('reference_words','')} |")
    note = ('Standard number-word/digit equivalents are normalized; ambiguous shorthand, unit names, negation and repetitions are not rewritten.'
            if args.normalization=='numeric' else 'Repetitions and number-format differences count as errors.')
    summary += ['', 'S/D/I = substitutions/deletions/insertions. '+note+' WER measures word errors, not clinical accuracy.', '',
                'Read `<audio_id>_errors.md` for compact error tables; CSV files include surrounding context. Normalized text and number conversion logs explain the scored representation.', '']
    for row in rows:
        if row.get('full_document_wer_percent') is not None:
            summary.append(f"- {row['audio_id']}: full-document comparison {row['full_document_wer_percent']:.2f}%; not a final WER. {row.get('reason','')}")
    (dest/'summary.md').write_text('\n'.join(summary)+'\n')
    print('OUTPUT_DIR='+str(dest))
    return 0 if all(r['status'] in ('evaluated','empty_reference') for r in rows) else 2

if __name__=='__main__':
    raise SystemExit(main())
