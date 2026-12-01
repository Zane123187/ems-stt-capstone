"""Repeatable CPU transcription timing; existing transcripts are never overwritten."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_sources(manifests):
    """Require identical recordings and return one shared, ordered selection."""
    if not manifests:
        raise ValueError('No model manifests supplied')
    expected = None
    selected = None
    for model, items in manifests.items():
        if not items:
            raise ValueError(f'No recordings selected for {model}')
        index = {}
        for item in items:
            audio_id = item['audio_id']
            if not isinstance(audio_id, str) or not audio_id or audio_id in index:
                raise ValueError(f'Invalid or duplicate audio ID for {model}: {audio_id!r}')
            index[audio_id] = (str((ROOT / item['audio_path']).resolve()), item['input_sha256'])
        if expected is None:
            expected = index
            selected = [{key: item[key] for key in ('audio_id', 'audio_path', 'input_sha256')} for item in items]
        elif index != expected:
            raise ValueError(f'Recording IDs, paths or hashes differ for {model}')
    for item in selected:
        if digest(ROOT / item['audio_path']) != item['input_sha256']:
            raise ValueError(f"Audio changed: {item['audio_id']}")
    return selected


def aggregate(trials, repeats, expected_audio_ids=None):
    groups = defaultdict(list)
    for row in trials:
        groups[row['model'], row['audio_id']].append(row)
    coverage = defaultdict(set)
    for model, audio_id in groups:
        coverage[model].add(audio_id)
    if not coverage:
        raise ValueError('No timing trials supplied')
    expected = set(expected_audio_ids) if expected_audio_ids is not None else next(iter(coverage.values()))
    if any(ids != expected for ids in coverage.values()):
        raise ValueError('Missing recordings or mismatched recording sets between models')
    per_audio = []
    for (model, audio_id), rows in groups.items():
        if len(rows) != repeats or {r['repeat'] for r in rows} != set(range(1, repeats + 1)):
            raise ValueError('Incomplete or duplicate trials')
        times = [r['transcription_seconds'] for r in rows]
        duration = rows[0]['audio_duration_seconds']
        if not all(math.isfinite(t) and t > 0 for t in times) or not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid timing or duration')
        if any(r['audio_duration_seconds'] != duration for r in rows):
            raise ValueError('Inconsistent duration')
        median = statistics.median(times)
        per_audio.append(dict(model=model, audio_id=audio_id, repeats=repeats,
            audio_duration_seconds=duration, median_seconds=median,
            min_seconds=min(times), max_seconds=max(times), median_rtf=median/duration))
    models = []
    for model in dict.fromkeys(r['model'] for r in per_audio):
        rows = [r for r in per_audio if r['model'] == model]
        models.append(dict(model=model, recordings=len(rows),
            mean_of_recording_medians_seconds=statistics.mean(r['median_seconds'] for r in rows),
            mean_median_rtf=statistics.mean(r['median_rtf'] for r in rows)))
    return per_audio, models


def csv_save(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(dest):
    os.environ['MPLCONFIGDIR'] = str(dest / '.matplotlib_cache')
    os.environ['XDG_CACHE_HOME'] = str(dest / '.cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = read(dest / 'per_audio.json')
    ids = list(dict.fromkeys(r['audio_id'] for r in rows))
    labels = {'sample_01': 'Sample 01', 'chris': 'Chris', 'k': 'K', 'je': 'JE', 'cz': 'CZ', 'dd': 'DD', 'jm': 'JM', 'ac': 'AC'}
    fig, ax = plt.subplots(figsize=(10, 6))
    for model, offset, color in [('turbo', -.18, '#2463A6'), ('small', .18, '#E58B32')]:
        data = [next(r for r in rows if r['model'] == model and r['audio_id'] == key) for key in ids]
        values = [r['median_seconds'] for r in data]
        x = [i + offset for i in range(len(ids))]
        ax.bar(x, values, width=.34, label='Whisper ' + model.capitalize(), color=color,
            yerr=[[r['median_seconds']-r['min_seconds'] for r in data],
                  [r['max_seconds']-r['median_seconds'] for r in data]], capsize=4)
        for pos, value, row in zip(x, values, data):
            ax.annotate(f'{value:.2f}', (pos, row['max_seconds']), xytext=(0, 7),
                        textcoords='offset points', ha='center', fontsize=10)
    ax.set_title('Whisper transcription time by recording', pad=16)
    ax.set_xticks(range(len(ids)), [labels.get(i, i) for i in ids])
    ax.set_xlabel('Recording')
    ax.set_ylabel('Transcription time (seconds)')
    ax.set_ylim(0, max(r['max_seconds'] for r in rows)*1.3)
    ax.yaxis.grid(True, alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(dest / 'transcription_time.png', dpi=200)
    fig.savefig(dest / 'transcription_time.pdf')
    plt.close(fig)


def validate_config(model_name, config):
    from .backends.whisper import decoding_settings
    if config.get('model') != model_name or config.get('threads') != 4:
        raise ValueError('This CPU comparison requires the named model and four threads')
    return decoding_settings(config)


def worker(model_name, dest, repeats):
    import numpy as np
    import soundfile as sf
    import torch
    import whisper
    config = read(dest / 'configs.json')[model_name]
    torch.set_num_threads(config['threads'])
    url = whisper._MODELS[config['model']]
    checkpoint = ROOT / 'models/whisper' / url.split('/')[-1]
    if not checkpoint.is_file() or digest(checkpoint) != url.split('/')[-2]:
        raise ValueError('Verified local checkpoint required; no download performed')
    sources = read(dest / 'sources.json')
    audio = {}
    for item in sources:
        path = ROOT / item['audio_path']
        if digest(path) != item['input_sha256']:
            raise ValueError(f'Audio changed: {path}')
        samples, rate = sf.read(path, dtype='float32')
        if rate != 16000 or samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError('This benchmark requires finite 16 kHz mono input')
        audio[item['audio_id']] = samples
    options = validate_config(model_name, config)
    start = time.perf_counter()
    model = whisper.load_model(config['model'], device='cpu', download_root=str(checkpoint.parent))
    load_seconds = time.perf_counter()-start
    print(f'{model_name}: loaded in {load_seconds:.2f}s; warming up', flush=True)
    start = time.perf_counter()
    model.transcribe(next(iter(audio.values())), **options)
    warmup_seconds = time.perf_counter()-start
    save(dest / f'{model_name}_metadata.json', dict(config=config, load_seconds=load_seconds,
         warmup_seconds=warmup_seconds, options=options, checkpoint=str(checkpoint),
         checkpoint_sha256=digest(checkpoint), sources=[{k: x[k] for k in ('audio_id','audio_path','input_sha256')} for x in sources]))
    trials = []
    ids = list(audio)
    out = dest / 'trial_outputs' / model_name
    out.mkdir(parents=True)
    for repeat in range(1, repeats+1):
        order = ids[(repeat-1)%len(ids):] + ids[:(repeat-1)%len(ids)]
        for audio_id in order:
            samples = audio[audio_id]
            start = time.perf_counter()
            result = model.transcribe(samples, **options)
            elapsed = time.perf_counter()-start
            raw = out / f'{audio_id}_repeat{repeat}.json'
            save(raw, result)
            trials.append(dict(model=model_name, audio_id=audio_id, repeat=repeat,
                transcription_seconds=elapsed, audio_duration_seconds=len(samples)/16000,
                rtf=elapsed/(len(samples)/16000), raw_response=str(raw.relative_to(dest))))
            save(dest / f'{model_name}_trials.json', trials)
            print(f'{model_name} | {audio_id} | repeat {repeat}/{repeats}: {elapsed:.3f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--plot-only', type=Path)
    parser.add_argument('--turbo-config', type=Path, default=ROOT / 'configs/whisper_turbo.json')
    parser.add_argument('--small-config', type=Path, default=ROOT / 'configs/whisper_small.json')
    parser.add_argument('--turbo-manifest', type=Path, default=ROOT / 'references/manifests/whisper_turbo.json')
    parser.add_argument('--small-manifest', type=Path, default=ROOT / 'references/manifests/whisper_small.json')
    parser.add_argument('--worker', choices=['turbo','small'], help=argparse.SUPPRESS)
    parser.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    if args.plot_only:
        plot(args.plot_only.resolve())
        return
    if args.worker:
        worker(args.worker, args.run_dir, args.repeats)
        return
    config_paths = dict(turbo=args.turbo_config.resolve(), small=args.small_config.resolve())
    configs = {name: read(path) for name, path in config_paths.items()}
    for name, config in configs.items():
        validate_config(name, config)
    if configs['turbo']['language'] != configs['small']['language']:
        raise ValueError('Both models must use the same language setting')
    manifest_paths = dict(turbo=args.turbo_manifest.resolve(), small=args.small_manifest.resolve())
    sources = validate_sources({name: read(path)['items'] for name, path in manifest_paths.items()})
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    dest = ROOT / 'results/timing' / run_id
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / 'sources.json', sources)
    save(dest / 'configs.json', configs)
    (dest / 'benchmark_source.py').write_text(Path(__file__).read_text())
    metadata = dict(status='running', repeats=args.repeats, python=sys.executable,
        platform=platform.platform(), machine=platform.machine(), device='cpu', precision='FP32', threads=4,
        started_utc=datetime.now(timezone.utc).isoformat(), model_order=['turbo','small'],
        source_manifests={k: str(v) for k, v in manifest_paths.items()},
        source_selection='sources.json', warmup_audio_id=sources[0]['audio_id'],
        config_snapshot='configs.json', config_paths={k: str(v) for k,v in config_paths.items()},
        profiles={name: c.get('profile', 'baseline') for name,c in configs.items()},
        protocol='Each model: fresh process, load once, first validated recording warm-up once, then repeated rounds with rotating audio order. Serial execution.',
        timing_scope='Wall time of model.transcribe on a preloaded audio array, including feature extraction and decoding. Excludes model loading, warm-up, audio reading and output saving.')
    save(dest / 'metadata.json', metadata)
    print(f'OUTPUT_DIR={dest}', flush=True)
    try:
        for model in ('turbo','small'):
            with (dest / f'{model}.log').open('w') as log:
                command = [sys.executable,'-u','-m','ems_stt.benchmark','--worker',model,
                           '--run-dir',str(dest),'--repeats',str(args.repeats)]
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=log, text=True)
                for line in process.stdout:
                    print(line, end='', flush=True)
                if process.wait():
                    raise RuntimeError(f'{model} failed: see {model}.log')
        trials = read(dest / 'turbo_trials.json') + read(dest / 'small_trials.json')
        per_audio, models = aggregate(trials, args.repeats, expected_audio_ids=[s['audio_id'] for s in sources])
        csv_save(dest / 'trials.csv', trials)
        for name, rows in [('per_audio',per_audio),('models',models)]:
            save(dest / f'{name}.json', rows)
            csv_save(dest / f'{name}.csv', rows)
        plot(dest)
        (dest / 'requirements.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'], text=True))
        lines = ['# Transcription timing','',metadata['timing_scope'],'',metadata['protocol'],'',
                 'Bars show the median; error bars show the observed minimum and maximum, not a confidence interval.',
                 'Model averages are the arithmetic mean of the selected recording medians. Results describe this computer and dataset.','']
        lines += ['', 'Profiles: ' + '; '.join(f"{name} = {config.get('profile', 'baseline')}, condition_on_previous_text={config.get('condition_on_previous_text', True)}" for name, config in configs.items()), '']
        lines += ['| Model | Recording | Median (s) | Min (s) | Max (s) | RTF |', '|---|---|---:|---:|---:|---:|']
        lines += [f"| {r['model']} | {r['audio_id']} | {r['median_seconds']:.3f} | {r['min_seconds']:.3f} | {r['max_seconds']:.3f} | {r['median_rtf']:.4f} |" for r in per_audio]
        lines += ['', '![Timing chart](transcription_time.png)', '',
                  '`trials.csv`: every measured run; `per_audio.csv`: recording summaries; `models.csv`: model averages.',
                  '`*_metadata.json`: loading/warm-up times, configuration and source hashes; `trial_outputs/`: predictions from these timing runs.']
        (dest / 'README.md').write_text('\n'.join(lines)+'\n')
        metadata.update(status='success', finished_utc=datetime.now(timezone.utc).isoformat(), measured_trials=len(trials))
        print(json.dumps(models, indent=2), flush=True)
    except Exception as exc:
        metadata.update(status='failed', error=str(exc))
        raise
    finally:
        save(dest / 'metadata.json', metadata)


if __name__ == '__main__':
    main()
