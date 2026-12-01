"""Summarize selected word-error counts and draw paired model boxplots."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('whisper_turbo', 'whisper_small')
ERRORS = (('I', 'insertions'), ('S', 'substitutions'), ('D', 'deletions'))
LABELS = {'sample_01': 'Sample 01', 'chris': 'Chris', 'k': 'K', 'je': 'JE', 'cz': 'CZ', 'dd': 'DD', 'jm': 'JM', 'ac': 'AC'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_counts(selection_path):
    """Validate selected paired evaluations without changing or rescoring text."""
    import jiwer
    selection = read(selection_path)
    if selection.get('normalization_mode') != 'numeric' or set(selection['models']) != set(MODELS):
        raise ValueError('Expected selected Turbo and Small numeric evaluations')
    rows, sources, identities = [], {}, {}
    order = None
    for model in MODELS:
        chosen = selection['models'][model]
        path = ROOT / chosen['metrics']
        metrics = read(path)
        if metrics['normalization_mode'] != 'numeric' or metrics['normalization'] != chosen['scoring_rule']:
            raise ValueError('Selected scoring rules do not match the metrics')
        if metrics['model_group'] != model:
            raise ValueError('Selected model and metrics model do not match')
        sources[model] = dict(path=str(path.relative_to(ROOT)), sha256=digest(path), data=metrics)
        ids, paired = [], {}
        for item in metrics['items']:
            aid = item['audio_id']
            if aid in ids or item['status'] != 'evaluated' or item.get('reference_scope') != 'confirmed':
                raise ValueError('Duplicate, failed or unconfirmed recording in selected results')
            ids.append(aid)
            for key in ('insertions', 'substitutions', 'deletions', 'reference_words'):
                if type(item[key]) is not int or item[key] < 0:
                    raise ValueError('Error counts and reference lengths must be nonnegative integers')
            n = item['reference_words']
            if n == 0 or item['substitutions'] + item['deletions'] > n:
                raise ValueError('Invalid reference length or aligned error counts')
            expected = sum(item[k] for _, k in ERRORS) / n
            if not math.isclose(expected, item['wer'], abs_tol=1e-12):
                raise ValueError('WER and S/D/I counts disagree')
            ref = (path.parent / f'{aid}_reference_normalized.txt').read_text()
            hyp = (path.parent / f'{aid}_hypothesis_normalized.txt').read_text()
            alignment = jiwer.process_words(ref, hyp)
            if any(getattr(alignment, k) != item[k] for _, k in ERRORS):
                raise ValueError('Saved normalized alignment and counts disagree')
            if alignment.hits + alignment.substitutions + alignment.deletions != n:
                raise ValueError('Saved normalized reference length changed')
            paired[aid] = (item['input_sha256'], item['reference_sha256'], n, ref)
            rows.append(dict(model=model, profile=chosen.get('profiles_by_audio', {}).get(aid, chosen['profile']), audio_id=aid,
                             **{k: item[k] for _, k in ERRORS}, reference_words=n))
        if len(ids) < 2:
            raise ValueError('At least two recordings are required for sample SD')
        if order is None:
            order = ids
            identities = paired
        elif paired != identities:
            raise ValueError('Models must have matching recordings and reference texts')
    rows.sort(key=lambda row: (MODELS.index(row['model']), order.index(row['audio_id'])))
    return selection, rows, sources


def summarize(rows):
    """One observation per recording, using sample SD (n - 1)."""
    result = []
    for model in MODELS:
        selected = [r for r in rows if r['model'] == model]
        if len(selected) < 2 or len({r['audio_id'] for r in selected}) != len(selected):
            raise ValueError('Need at least two unique recordings per model')
        for symbol, key in ERRORS:
            values = [r[key] for r in selected]
            result.append(dict(model=model, profile=selected[0]['profile'] if len({r['profile'] for r in selected}) == 1 else 'mixed_ac_fallback', error_type=symbol,
                               n=len(values), avg=statistics.mean(values), sd=statistics.stdev(values),
                               median=statistics.median(values)))
    return result


def csv_save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, dest):
    os.environ['MPLCONFIGDIR'] = str(dest / '.matplotlib_cache')
    os.environ['XDG_CACHE_HOME'] = str(dest / '.cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cbook import boxplot_stats
    from matplotlib.patches import Patch
    import numpy as np
    fig, ax = plt.subplots(figsize=(9, 5.8))
    styles = [('whisper_turbo', -.19, '#2463A6', '', 'Whisper Turbo'),
              ('whisper_small', .19, '#E58B32', '///', 'Whisper Small')]
    box_stats, legend = [], []
    for model, offset, color, hatch, label in styles:
        datasets = [[r[key] for r in rows if r['model'] == model] for _, key in ERRORS]
        positions = np.arange(1, 4) + offset
        boxes = ax.boxplot(datasets, positions=positions, widths=.30, patch_artist=True,
                           whis=1.5, showfliers=False, manage_ticks=False,
                           medianprops=dict(color='black', linewidth=1.6),
                           whiskerprops=dict(color='#333333'), capprops=dict(color='#333333'))
        for patch in boxes['boxes']:
            patch.set(facecolor=color, edgecolor='#222222', hatch=hatch, alpha=.85)
        for pos, values, (symbol, _) in zip(positions, datasets, ERRORS):
            # Fixed offsets keep all observations visible, including equal counts.
            ax.scatter(pos + np.linspace(-.055, .055, len(values)), values,
                       s=23, color='#222222', edgecolors='white', linewidths=.45, zorder=4)
            stat = boxplot_stats(values, whis=1.5)[0]
            box_stats.append(dict(model=model, error_type=symbol, values=values,
                q1=float(stat['q1']), median=float(stat['med']), q3=float(stat['q3']),
                whisker_low=float(stat['whislo']), whisker_high=float(stat['whishi']),
                outliers=[float(x) for x in stat['fliers']]))
        legend.append(Patch(facecolor=color, edgecolor='#222222', hatch=hatch, label=label, alpha=.85))
    ax.set_xticks([1, 2, 3], ['I\nInsertions', 'S\nSubstitutions', 'D\nDeletions'])
    ax.set_ylabel('Word error count per recording')
    ax.set_title('Whisper word error counts by model', pad=15)
    ax.set_ylim(-.6, max(r[k] for r in rows for _, k in ERRORS) + 3)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.yaxis.grid(True, alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(handles=legend, loc='upper right')
    fig.tight_layout()
    fig.savefig(dest / 'isd_boxplot.png', dpi=220)
    fig.savefig(dest / 'isd_boxplot.pdf')
    plt.close(fig)
    save(dest / 'boxplot_statistics.json', box_stats)


def report(rows, summary):
    ids = list(dict.fromkeys(r['audio_id'] for r in rows))
    lines = ['# Word error counts', '',
        'Turbo profile: ' + ', '.join(sorted({r['profile'] for r in rows if r['model'] == 'whisper_turbo'})) + '. Small profile: ' + ', '.join(sorted({r['profile'] for r in rows if r['model'] == 'whisper_small'})) + '. Both use numeric normalization (`ems_numeric_v1`).', '',
        '## Counts by recording', '', '| Recording | Turbo I | Turbo S | Turbo D | Small I | Small S | Small D |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for aid in ids:
        pair = [next(r for r in rows if r['audio_id'] == aid and r['model'] == model) for model in MODELS]
        counts = [str(r[k]) for r in pair for _, k in ERRORS]
        lines.append('| ' + ' | '.join([LABELS.get(aid, aid)] + counts) + ' |')
    lines += ['', '## Across-recording statistics', '', '| Model | Error | n | AVG | SD | Median |',
              '|---|---|---:|---:|---:|---:|']
    for r in summary:
        label = 'Whisper Turbo' if r['model'] == 'whisper_turbo' else 'Whisper Small'
        lines.append(f"| {label} | {r['error_type']} | {r['n']} | {r['avg']:.2f} | {r['sd']:.2f} | {r['median']:.2f} |")
    lines += ['', f'I = insertions, S = substitutions, D = deletions. Values are word counts, not percentages. AVG is the arithmetic mean. SD is sample standard deviation, using n - 1; statistics describe {len(ids)} recordings, not repeated timing trials.', '',
        '![I/S/D boxplot](isd_boxplot.png)', '',
        f'Each box contains {len(ids)} recording counts: the line is the median and the box spans the 25th–75th percentiles (linear interpolation). Whiskers reach the furthest observation within 1.5 IQR. Dots show every observation, including outliers. Small uses diagonal hatching. The boxes do not show mean ± SD.', '',
        'Counts follow the existing WER token alignment, including its numeric and punctuation normalization. They are not clinical-error counts. Recordings have different reference word counts; this figure compares raw counts and does not establish statistical significance.', '',
        '`counts.csv`: model/recording counts; `summary_statistics.csv`: AVG, sample SD and median; `boxplot_statistics.json`: exact plotted values and quartiles. Selection and metric snapshots plus source hashes are retained. Existing audio, transcripts, WER evaluations and timing plots are unchanged.', '',
        '## Reproduce', '', '```bash', 'PYTHONPATH=src python -m ems_stt.error_statistics', '```', '',
        'This creates a new result folder from the explicitly selected evaluations. It does not run speech models.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, default=ROOT / 'results/evaluations/current/selection.json')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    selection, rows, sources = load_counts(args.selection)
    summary = summarize(rows)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    dest = args.output_dir or ROOT / 'results/error_statistics' / run_id
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / 'selection_snapshot.json', selection)
    for model, source in sources.items():
        save(dest / f'{model}_metrics_snapshot.json', source['data'])
    csv_save(dest / 'counts.csv', rows)
    csv_save(dest / 'summary_statistics.csv', summary)
    save(dest / 'data.json', dict(counts=rows, summary=summary))
    plot(rows, dest)
    (dest / 'summary.md').write_text(report(rows, summary), encoding='utf-8')
    (dest / 'analysis_source.py').write_text(Path(__file__).read_text(), encoding='utf-8')
    save(dest / 'metadata.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        selection_path=str(args.selection.resolve()), selection_sha256=digest(args.selection),
        sources={k: {x:v for x,v in source.items() if x != 'data'} for k, source in sources.items()},
        sample_unit='one recording per model; no timing-trial replication',
        sd_definition='sample standard deviation, denominator n - 1',
        plot_definition='quartiles: linear interpolation; whiskers: 1.5 IQR; dots: all observations'))
    print('OUTPUT_DIR=' + str(dest.resolve()))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
