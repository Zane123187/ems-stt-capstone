"""Compare frozen lexical scoring rules without running a speech model."""
import argparse
import csv
import importlib.metadata
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from .evaluate import ROOT, NORMALIZATION_RULES


def comparison_row(basic, punctuation):
    if basic['audio_id'] != punctuation['audio_id']:
        raise ValueError('Audio IDs differ between scoring rules.')
    for key in ['model', 'run_id', 'input_sha256', 'reference_sha256', 'hypothesis_sha256', 'reference_version']:
        if basic.get(key) != punctuation.get(key):
            raise ValueError(f'Cannot compare different sources: {key}')
    ready = basic['status'] == punctuation['status'] == 'evaluated'
    row = {
        'audio_id': basic['audio_id'], 'model': basic.get('model'),
        'status': 'compared' if ready else 'incomplete',
        'basic_status': basic['status'], 'punctuation_status': punctuation['status'],
        'basic_wer_percent': basic.get('wer_percent'),
        'punctuation_wer_percent': punctuation.get('wer_percent'),
        'change_percentage_points': punctuation['wer_percent'] - basic['wer_percent'] if ready else None,
        'run_id': basic.get('run_id'),
        'input_sha256': basic.get('input_sha256'),
        'reference_sha256': basic.get('reference_sha256'),
        'hypothesis_sha256': basic.get('hypothesis_sha256'),
        'reference_version': basic.get('reference_version'),
    }
    for mode, result in [('basic', basic), ('punctuation', punctuation)]:
        for field in ['reference_words', 'substitutions', 'deletions', 'insertions']:
            row[f'{mode}_{field}'] = result.get(field)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--turbo-manifest', type=Path, default=ROOT/'references/manifests/whisper_turbo.json')
    parser.add_argument('--small-manifest', type=Path, default=ROOT/'references/manifests/whisper_small.json')
    args = parser.parse_args()
    dest = ROOT/'results/evaluations/punctuation_comparison'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    selected_manifests = {}
    for model, manifest in [('turbo', args.turbo_manifest), ('small', args.small_manifest)]:
        data = json.loads(manifest.read_text())
        ids = [item['audio_id'] for item in data['items']]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate audio IDs in '+str(manifest))
        # Use a saved selection for exact reproduction, without altering source manifests.
        saved_manifest = dest/f'manifest_{model}.json'
        saved_manifest.write_text(json.dumps(data, indent=2)+'\n')
        selected_manifests[model] = str(manifest.resolve())
        results = {}
        for mode in ('basic', 'punctuation'):
            target = dest/model/mode
            run = subprocess.run([
                sys.executable, '-m', 'ems_stt.evaluate', '--manifest', str(saved_manifest),
                '--normalization', mode, '--output-dir', str(target),
            ], cwd=ROOT, capture_output=True, text=True)
            (dest/f'{model}_{mode}.log').write_text(run.stdout+run.stderr)
            if run.returncode not in (0, 2) or not (target/'metrics.json').is_file():
                raise RuntimeError(f'Evaluation failed: {model}/{mode}; see run log.')
            metrics = json.loads((target/'metrics.json').read_text())
            results[mode] = {r['audio_id']: r for r in metrics['items']}
            if set(results[mode]) != set(ids):
                raise ValueError('Missing or duplicate evaluation records.')
        for audio_id in ids:
            row = comparison_row(results['basic'][audio_id], results['punctuation'][audio_id])
            row['basic_result'] = f'{model}/basic/metrics.json'
            row['punctuation_result'] = f'{model}/punctuation/metrics.json'
            rows.append(row)
    output = {'normalization_rules': {mode:NORMALIZATION_RULES[mode] for mode in ('basic','punctuation')}, 'selected_manifests': selected_manifests,
              'jiwer_version': importlib.metadata.version('jiwer'), 'items': rows,
              'change_definition': 'punctuation WER minus basic WER, in percentage points; negative means lower WER'}
    (dest/'comparison.json').write_text(json.dumps(output, indent=2)+'\n')
    with (dest/'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ['# Punctuation scoring comparison', '',
             '| Recording | Model | Basic WER | Punctuation WER | Change (pp) |',
             '|---|---|---:|---:|---:|']
    for r in rows:
        if r['status'] == 'compared':
            lines.append(f"| {r['audio_id']} | {r['model']} | {r['basic_wer_percent']:.2f}% | {r['punctuation_wer_percent']:.2f}% | {r['change_percentage_points']:+.2f} |")
        else:
            lines.append(f"| {r['audio_id']} | {r['model']} | Pending | Pending | — |")
    lines += ['', 'Negative change means lower WER. The model output did not change; only the scoring representation changed. The baseline already removes some punctuation. New punctuation rules can change the number of reference tokens, so both denominators and S/D/I counts are recorded in comparison.csv.', '',
              'Number words are not converted to digits, contractions are not expanded, and repeated output is not removed. Numeric punctuation, signs and unit symbols are retained. Lower WER here does not establish improved clinical recognition.', '',
              '## Inspect individual errors', '',
              '- [Turbo basic summary](turbo/basic/summary.md) · [Turbo punctuation summary](turbo/punctuation/summary.md)',
              '- [Small basic summary](small/basic/summary.md) · [Small punctuation summary](small/punctuation/summary.md)', '',
              'Each scoring directory contains word alignments, normalized REF/HYP snapshots, the unmodified extracted reference snapshot, and CSV/JSON metrics. The saved manifest files identify the exact inputs for this comparison. Original audio, source documents and model predictions are unchanged.', '']
    (dest/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:5+len(rows)]))
    print('OUTPUT_DIR='+str(dest))
    return 0 if all(r['status'] == 'compared' for r in rows) else 2


if __name__ == '__main__':
    raise SystemExit(main())
