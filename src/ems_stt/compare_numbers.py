"""Compare punctuation-only and number-normalized WER on saved predictions."""
import argparse
import csv
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from .evaluate import ROOT, NORMALIZATION_RULES


def write_csv(path, rows, columns):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--turbo-manifest',type=Path,default=ROOT/'references/manifests/whisper_turbo.json')
    parser.add_argument('--small-manifest',type=Path,default=ROOT/'references/manifests/whisper_small.json')
    args=parser.parse_args()
    dest=ROOT/'results/evaluations/numeric_comparison'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    rows, remaining, changes=[],[],[]
    source_fields=['audio_id','model','run_id','input_sha256','reference_sha256','hypothesis_sha256','reference_version']
    expected_sources=None
    for model,manifest in [('turbo',args.turbo_manifest),('small',args.small_manifest)]:
        data=json.loads(manifest.read_text())
        ids=[i['audio_id'] for i in data['items']]
        if not ids or len(ids)!=len(set(ids)):
            raise ValueError('Empty or duplicate recording selection')
        sources={i['audio_id']:(i['input_sha256'],i['reference'],i.get('reference_sha256'),i['reference_version']) for i in data['items']}
        if expected_sources is None:
            expected_sources=sources
        elif sources!=expected_sources:
            raise ValueError('Models must use identical audio and references')
        saved=dest/f'manifest_{model}.json'
        saved.write_text(json.dumps(data,indent=2)+'\n')
        evaluations={}
        for mode in ('punctuation','numeric'):
            target=dest/model/mode
            run=subprocess.run([sys.executable,'-m','ems_stt.evaluate','--manifest',str(saved),
                '--normalization',mode,'--output-dir',str(target)],cwd=ROOT,capture_output=True,text=True)
            (dest/f'{model}_{mode}.log').write_text(run.stdout+run.stderr)
            if run.returncode not in (0,2) or not (target/'metrics.json').is_file():
                raise RuntimeError(f'Failed {model}/{mode}; inspect log')
            items=json.loads((target/'metrics.json').read_text())['items']
            if len(items)!=len(ids) or {i['audio_id'] for i in items}!=set(ids):
                raise ValueError('Evaluation recording set differs')
            evaluations[mode]={i['audio_id']:i for i in items}
        for aid in ids:
            before=evaluations['punctuation'][aid]
            after=evaluations['numeric'][aid]
            if any(before.get(k)!=after.get(k) for k in source_fields):
                raise ValueError('Scoring inputs changed between rules')
            ready=before['status']==after['status']=='evaluated'
            row=dict(model=model,audio_id=aid,status='compared' if ready else 'incomplete',
                punctuation_wer_percent=before.get('wer_percent'),numeric_wer_percent=after.get('wer_percent'),
                change_percentage_points=after['wer_percent']-before['wer_percent'] if ready else None)
            for prefix,result in [('punctuation',before),('numeric',after)]:
                for field in ['reference_words','substitutions','deletions','insertions']:
                    row[f'{prefix}_{field}']=result.get(field)
            rows.append(row)
            if ready:
                with (dest/model/'numeric'/f'{aid}_errors.csv').open() as stream:
                    remaining.extend(dict(model=model,audio_id=aid,**error) for error in csv.DictReader(stream))
                with (dest/model/'numeric'/f'{aid}_numeric_changes.csv').open() as stream:
                    changes.extend(dict(model=model,audio_id=aid,**edit) for edit in csv.DictReader(stream))
    write_csv(dest/'comparison.csv',rows,list(rows[0]))
    error_columns=['model','audio_id','error_id','type','reference','hypothesis','substitutions','deletions','insertions',
                   'reference_token_start','reference_token_end','hypothesis_token_start','hypothesis_token_end',
                   'reference_context','hypothesis_context']
    write_csv(dest/'remaining_errors.csv',remaining,error_columns)
    write_csv(dest/'numeric_changes.csv',changes,['model','audio_id','side','input_token_start','input_token_end','before','after'])
    (dest/'comparison.json').write_text(json.dumps(dict(normalization_rules={m:NORMALIZATION_RULES[m] for m in ('punctuation','numeric')},
        items=rows,source_manifests=['manifest_turbo.json','manifest_small.json']),indent=2)+'\n')
    lines=['# Number-normalized WER comparison','',
           'Same saved predictions and references, two scoring representations. This is a supplemental metric; source text and model weights are unchanged.', '',
           '| Recording | Model | Punctuation WER | Numeric WER | S | D | I | Numeric REF words |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['status']=='compared':
            lines.append(f"| {r['audio_id']} | {r['model']} | {r['punctuation_wer_percent']:.2f}% | {r['numeric_wer_percent']:.2f}% | {r['numeric_substitutions']} | {r['numeric_deletions']} | {r['numeric_insertions']} | {r['numeric_reference_words']} |")
        else:
            lines.append(f"| {r['audio_id']} | {r['model']} | Pending | Pending | | | | |")
    lines += ['', '## Read individual errors','',
              '- [Turbo numeric summary](turbo/numeric/summary.md)',
              '- [Small numeric summary](small/numeric/summary.md)', '',
              'Open `<audio_id>_errors.md` for compact REF/HYP error tables; `<audio_id>_alignment.txt` wraps at 100 columns. `remaining_errors.csv` combines all remaining differences with context. `numeric_changes.csv` records every numeric conversion after punctuation normalization.', '',
              'Examples treated equally: five/5, seventy-two/72, one hundred and ten/110, one point two zero/1.20, ninety four percent/94%. Signs are preserved. English cardinals use explicit hundred/thousand/million grouping.', '',
              'Ambiguous shorthand is not inferred: one twenty becomes 1 20, not 120; four five remains 4 5, not 45 or 4–5; six fifteen is not automatically interpreted as a clock time. Unit abbreviations, compounds, contractions, drug names, negation, self-corrections and repetitions are not rewritten.', '',
              'Numeric WER uses a different token count. S/D/I come from one minimum-edit alignment and can be reassigned when tokens change; inspect both reference counts and error counts in comparison.csv. Lower WER does not mean the speech model improved or establish clinical safety.']
    for model in ('turbo','small'):
        lines += ['',f'### {model.capitalize()} error tables','']
        lines += [f'- [{aid}]({model}/numeric/{aid}_errors.md)' for aid in ids]
    (dest/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:7+len(rows)]))
    print('OUTPUT_DIR='+str(dest),flush=True)
    return 0 if all(r['status']=='compared' for r in rows) else 2


if __name__=='__main__':
    raise SystemExit(main())
