"""Plot important I/S/D word errors from validated contextual classifications."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

from ems_stt.error_statistics import load_counts

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('whisper_turbo', 'whisper_small')
ERRORS = (('I', 'insertions'), ('S', 'substitutions'), ('D', 'deletions'))
LABELS = dict(sample_01='Sample 01', chris='Chris', k='K', je='JE', cz='CZ', dd='DD', jm='JM', ac='AC')
STYLES = [('whisper_turbo', -.19, '#2463A6', '', 'Whisper Turbo'),
          ('whisper_small', .19, '#E58B32', '///', 'Whisper Small')]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def important_counts(folder, selection_path):
    selection, evaluated, sources = load_counts(selection_path)
    metadata = read(folder / 'metadata.json')
    classified = read(folder / 'classification.json')['rows']
    if len({r['id'] for r in classified}) != len(classified):
        raise ValueError('Duplicate classification IDs')
    for row in classified:
        if row['label'] not in ('Important', 'Unimportant'):
            raise ValueError('Every edit needs an explicit binary classification')
        if type(row['word_count']) is not int or row['word_count'] <= 0:
            raise ValueError('Invalid classified word count')
    result = []
    for model in MODELS:
        short = model.removeprefix('whisper_')
        if metadata['metrics_hashes'].get(short) != sources[model]['sha256']:
            raise ValueError(f'Stale importance classification for {model}')
        with (folder / f'counts_{short}.csv').open(encoding='utf-8-sig', newline='') as stream:
            table = list(csv.DictReader(stream))
        if len({r['recording'].lower() for r in table}) != len(table):
            raise ValueError('Duplicate recording in classification counts')
        expected = [r for r in evaluated if r['model'] == model]
        if {r['recording'].lower() for r in table} != {r['audio_id'] for r in expected}:
            raise ValueError('Classified and evaluated recording sets differ')
        for metric in expected:
            aid = metric['audio_id']
            row = next(r for r in table if r['recording'].lower() == aid)
            if row['model'] != short or row['profile'] != metric['profile']:
                raise ValueError('Model/profile mismatch in importance counts')
            output = dict(model=model, profile=metric['profile'], audio_id=aid)
            detail = [r for r in classified if r['model'] == short and r['audio_id'] == aid]
            for symbol, key in ERRORS:
                imp, unimp = int(row[f'{symbol}_important']), int(row[f'{symbol}_unimportant'])
                if min(imp, unimp) < 0 or imp + unimp != metric[key]:
                    raise ValueError('Importance counts do not reconcile with WER')
                for label, count in [('Important', imp), ('Unimportant', unimp)]:
                    total = sum(r['word_count'] for r in detail
                                if r['error_type'] == symbol and r['label'] == label)
                    if total != count:
                        raise ValueError('Detailed classifications do not reconcile with CSV')
                output[f'important_{key}'] = imp
            output['important_total'] = sum(output[f'important_{key}'] for _, key in ERRORS)
            result.append(output)
    if len(classified) != sum(1 for row in result for r in classified
                              if r['model'] == row['model'].removeprefix('whisper_')
                              and r['audio_id'] == row['audio_id']):
        raise ValueError('Unexpected classifications outside the selected dataset')
    return selection, result, sources


def summarize(rows):
    summaries = []
    for model in MODELS:
        chosen = [r for r in rows if r['model'] == model]
        for name, key in [('Total', 'important_total')] + [(s, f'important_{k}') for s, k in ERRORS]:
            values = [r[key] for r in chosen]
            if len(values) < 2:
                raise ValueError('Need at least two recordings for sample SD')
            summaries.append(dict(model=model, error_type=name, recordings=len(values),
                                  total=sum(values), avg=statistics.mean(values),
                                  sd=statistics.stdev(values), median=statistics.median(values)))
    return summaries


def plot(rows, dest):
    os.environ['MPLCONFIGDIR'] = str(dest / '.matplotlib_cache')
    os.environ['XDG_CACHE_HOME'] = str(dest / '.cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cbook import boxplot_stats
    from matplotlib.patches import Patch
    import numpy as np

    ids = [r['audio_id'] for r in rows if r['model'] == MODELS[0]]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for model, offset, color, hatch, label in STYLES:
        values = [next(r['important_total'] for r in rows if r['model'] == model and r['audio_id'] == aid) for aid in ids]
        x = np.arange(len(ids)) + offset
        bars = ax.bar(x, values, width=.34, color=color, edgecolor='#333333', linewidth=.6, hatch=hatch, label=label)
        ax.bar_label(bars, labels=[str(v) for v in values], padding=5, fontsize=10)
    ax.set_xticks(range(len(ids)), [LABELS.get(aid, aid) for aid in ids])
    ax.set_xlabel('Recording')
    ax.set_ylabel('Important word error count (I + S + D)')
    ax.set_title('Important word errors by recording', pad=14)
    ax.set_ylim(0, max(r['important_total'] for r in rows) + 1.4)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.yaxis.grid(True, alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(dest / 'important_errors_bar.png', dpi=220)
    fig.savefig(dest / 'important_errors_bar.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={'width_ratios': [1, 1.8]})
    stats = []
    for panel, ax in enumerate(axes):
        for index, (model, offset, color, hatch, label) in enumerate(STYLES):
            keys = [('Total', 'important_total')] if panel == 0 else [(s, f'important_{k}') for s, k in ERRORS]
            values = [[r[key] for r in rows if r['model'] == model] for _, key in keys]
            positions = [index + 1] if panel == 0 else np.arange(1, 4) + offset
            boxes = ax.boxplot(values, positions=positions, widths=.34 if panel == 0 else .30,
                               patch_artist=True, showfliers=False, manage_ticks=False, whis=1.5,
                               medianprops=dict(color='black', linewidth=1.7),
                               whiskerprops=dict(color='#333333'), capprops=dict(color='#333333'))
            for patch in boxes['boxes']:
                patch.set(facecolor=color, edgecolor='#333333', hatch=hatch, alpha=.85)
            for pos, data, (name, _) in zip(positions, values, keys):
                ax.scatter(pos + np.linspace(-.055, .055, len(data)), data, s=25,
                           color='#222222', edgecolors='white', linewidths=.5, zorder=4)
                s = boxplot_stats(data, whis=1.5)[0]
                stats.append(dict(model=model, error_type=name, values=data, q1=float(s['q1']),
                                  median=float(s['med']), q3=float(s['q3']),
                                  whisker_low=float(s['whislo']), whisker_high=float(s['whishi']),
                                  outliers=[float(v) for v in s['fliers']]))
        ax.set_ylim(-.4, max(r['important_total'] for r in rows) + 1)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.yaxis.grid(True, alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_xticks([1, 2], ['Whisper Turbo', 'Whisper Small'])
    axes[0].set_title('Total important errors per recording', pad=12)
    axes[0].set_ylabel('Important word error count')
    axes[1].set_xticks([1, 2, 3], ['I\nInsertions', 'S\nSubstitutions', 'D\nDeletions'])
    axes[1].set_title('Important errors by type', pad=12)
    legend = [Patch(facecolor=color, edgecolor='#333333', hatch=hatch, alpha=.85, label=label)
              for _, _, color, hatch, label in STYLES]
    fig.legend(handles=legend, loc='upper center', ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .91])
    fig.savefig(dest / 'important_errors_boxplot.png', dpi=220)
    fig.savefig(dest / 'important_errors_boxplot.pdf')
    plt.close(fig)
    save(dest / 'boxplot_statistics.json', stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--importance-dir', type=Path, default=ROOT / 'results/error_importance/20261116T170617Z_eight_recordings')
    parser.add_argument('--selection', type=Path, default=ROOT / 'results/evaluations/current/selection.json')
    parser.add_argument('--output-dir', type=Path, help='New directory; must not already exist.')
    parser.add_argument('--plot-only', type=Path, help='Redraw the saved important_counts.json without reading current data.')
    args = parser.parse_args()
    if args.plot_only:
        plot(read(args.plot_only / 'important_counts.json'), args.plot_only)
        return
    folder, selected = args.importance_dir.resolve(), args.selection.resolve()
    selection, rows, metrics = important_counts(folder, selected)
    summary = summarize(rows)
    run = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest = args.output_dir or ROOT / 'results/error_importance/charts' / run
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / 'important_counts.json', rows)
    csv_save(dest / 'important_counts.csv', rows)
    save(dest / 'summary_statistics.json', summary)
    csv_save(dest / 'summary_statistics.csv', summary)
    save(dest / 'selection_snapshot.json', selection)
    for name in ['counts_turbo.csv', 'counts_small.csv']:
        shutil.copy2(folder / name, dest / ('source_' + name))
    shutil.copy2(Path(__file__), dest / 'plot_source.py')
    plot(rows, dest)
    sources = [folder / name for name in ['counts_turbo.csv', 'counts_small.csv', 'classification.json', 'metadata.json']] + [selected]
    save(dest / 'metadata.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
         python=__import__('sys').executable, sources={str(p): digest(p) for p in sources},
         selected_metrics={m: dict(path=v['path'], sha256=v['sha256']) for m, v in metrics.items()},
         counting_unit='WER word edits classified Important; not unique clinical incidents',
         sample_unit='one selected output per recording/model; not repeated timing trials',
         classification_note='Existing assistant contextual text judgments; no independent audio or clinical validation',
         box_definition='Q1-Q3: linear interpolation; whiskers 1.5 IQR; dots show every observation; sample SD uses n-1'))
    lines = ['# Important word error charts', '',
             '[Bar chart PNG](important_errors_bar.png) · [PDF](important_errors_bar.pdf)', '',
             '[Boxplot PNG](important_errors_boxplot.png) · [PDF](important_errors_boxplot.pdf)', '',
             '| Recording | Turbo I | S | D | Total | Small I | S | D | Total |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    ids = [r['audio_id'] for r in rows if r['model'] == MODELS[0]]
    for aid in ids:
        pair = [next(r for r in rows if r['audio_id'] == aid and r['model'] == m) for m in MODELS]
        values = [str(r[k]) for r in pair for k in ['important_insertions', 'important_substitutions', 'important_deletions', 'important_total']]
        lines.append('| ' + ' | '.join([LABELS.get(aid, aid)] + values) + ' |')
    lines += ['', '| Model | Important total | AVG per recording | Sample SD | Median |',
              '|---|---:|---:|---:|---:|']
    for r in summary:
        if r['error_type'] == 'Total':
            lines.append(f"| {r['model']} | {r['total']} | {r['avg']:.2f} | {r['sd']:.2f} | {r['median']:.2f} |")
    lines += ['', 'The bar chart shows important I+S+D per recording. The boxplot left panel shows total important errors; the right panel separates important I/S/D. Each box uses eight recording observations. Small has diagonal hatching. Dots show all observations, including zeros and outliers; a flat box can result when most counts are zero.', '',
              'Counts follow the current contextual importance labels. They are word edits, not distinct clinical events, and have not received independent audio or clinical validation. All important/unimportant partitions were checked against the current WER I/S/D and detailed classifications. No recordings were transcribed or labels changed. This small descriptive comparison does not establish statistical significance.', '',
              'Regenerate from the project root:', '', '```bash',
              'PYTHONPATH=src python -m ems_stt.importance_statistics', '```', '',
              'This creates a new output directory. Use --plot-only with a saved chart directory to redraw that snapshot.']
    (dest / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('OUTPUT_DIR=' + str(dest))
    print(json.dumps([r for r in summary if r['error_type'] == 'Total'], indent=2))


if __name__ == '__main__':
    main()
