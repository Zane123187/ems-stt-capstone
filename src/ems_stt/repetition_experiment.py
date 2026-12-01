"""Isolated Turbo repetition experiments; no source transcript is edited."""
import argparse
from collections import Counter
from contextlib import redirect_stderr
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import uuid
from .benchmark import ROOT, digest, read, save
from .evaluate import normalize, read_reference, score

TEMPERATURES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
VARIANTS = {
    'baseline': dict(temperature=0.0, condition_on_previous_text=True),
    'no_context': dict(temperature=0.0, condition_on_previous_text=False),
    'fallback': dict(temperature=TEMPERATURES, condition_on_previous_text=True),
    'no_context_fallback': dict(temperature=TEMPERATURES, condition_on_previous_text=False),
}


def repetition_metrics(text):
    sentences = [re.sub(r'\s+', ' ', s.lower().strip(' .!?'))
                 for s in re.split(r'(?<=[.!?])\s+', text.strip())]
    longest = run = 0
    previous = None
    for sentence in sentences:
        if len(sentence.split()) < 3:
            run, previous = 0, None
            continue
        run = run + 1 if sentence == previous else 1
        longest = max(longest, run)
        previous = sentence
    return dict(max_consecutive_sentence_count=longest,
        question_phrase_count=text.lower().count('we have a question'),
        immobilization_phrase_count=len(re.findall(r"we(?:'ve| have) immobilized the limb", text.lower())))


def load_inputs():
    import soundfile as sf
    import numpy as np
    items = read(ROOT/'references/manifests/whisper_turbo.json')['items']
    inputs = {}
    for item in items:
        path = ROOT/item['audio_path']
        if digest(path) != item['input_sha256'] or digest(ROOT/item['reference']) != item['reference_sha256']:
            raise ValueError('Audio or reference changed')
        audio, sr = sf.read(path, dtype='float32')
        if sr != 16000 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise ValueError('Expected finite 16 kHz mono WAV')
        inputs[item['audio_id']] = (item, audio, read_reference(ROOT/item['reference']))
    return inputs


def load_model():
    import torch
    import whisper
    torch.set_num_threads(4)
    url = whisper._MODELS['turbo']
    path = ROOT/'models/whisper'/url.split('/')[-1]
    if not path.is_file() or digest(path) != url.split('/')[-2]:
        raise ValueError('Verified local Turbo checkpoint required')
    start = time.perf_counter()
    model = whisper.load_model('turbo', device='cpu', download_root=str(path.parent))
    return model, dict(checkpoint=str(path), checkpoint_sha256=digest(path), load_seconds=time.perf_counter()-start)


def run_one(model, inputs, variant, aid, repeat, dest):
    import torch
    item, audio, reference = inputs[aid]
    index = list(inputs).index(aid)
    seed = 20261102 + index*100 + repeat - 1
    torch.manual_seed(seed)
    options = dict(language=None, task='transcribe', fp16=False, verbose=False, **VARIANTS[variant])
    folder = dest/aid/f'repeat{repeat}'
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    raw = model.transcribe(audio, **options)
    seconds = time.perf_counter()-start
    save(folder/'raw_response.json', raw)
    (folder/'transcript.txt').write_text(raw['text'].strip()+'\n')
    metric = score(reference, raw['text'], 'numeric')
    alignment = metric.pop('alignment')
    (folder/'alignment.txt').write_text(alignment)
    baseline = read(ROOT/item['hypothesis'])
    base_metric = score(reference, baseline['text'], 'numeric')
    summary = dict(variant=variant, audio_id=aid, repeat=repeat, seed=seed,
        transcription_seconds=seconds, audio_duration_seconds=len(audio)/16000,
        decode_settings=options, **metric, **repetition_metrics(raw['text']),
        baseline_numeric_wer=base_metric['wer'], baseline_substitutions=base_metric['substitutions'],
        baseline_deletions=base_metric['deletions'], baseline_insertions=base_metric['insertions'],
        max_compression_ratio=max(s['compression_ratio'] for s in raw['segments']) if raw['segments'] else None,
        out_of_range_segments=sum(not 0<=s['start']<=s['end']<=len(audio)/16000 for s in raw['segments']),
        output_dir=str(folder.relative_to(ROOT)))
    save(folder/'metrics.json', summary)
    print(f"{variant} | {aid} | repeat {repeat} | WER={100*metric['wer']:.2f}% | max repeat={summary['max_consecutive_sentence_count']} | compression={summary['max_compression_ratio']:.2f} | {seconds:.2f}s", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-run', type=Path)
    parser.add_argument('--variant', choices=list(VARIANTS))
    args = parser.parse_args()
    if args.validate_run and (not args.variant or args.variant=='baseline'):
        parser.error('Validation requires a non-baseline variant')
    if args.validate_run:
        dest = args.validate_run.resolve()
        if not (dest/'screening.json').is_file():
            parser.error('Screening run not found')
    else:
        name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
        dest = ROOT/'results/repetition_experiments'/name
        dest.mkdir(parents=True, exist_ok=False)
    print('OUTPUT_DIR='+str(dest), flush=True)
    inputs = load_inputs()
    model, load = load_model()
    with (dest/('validation.log' if args.validate_run else 'screening.log')).open('w') as log, redirect_stderr(log):
        start = time.perf_counter()
        model.transcribe(inputs['sample_01'][1], language=None, task='transcribe', fp16=False,
                         temperature=0.0, verbose=False, condition_on_previous_text=True)
        load['warmup_seconds'] = time.perf_counter()-start
        if args.validate_run:
            rows=[]
            for aid in inputs:
                for repeat in range(1,4) if aid in ('k','je') else (1,):
                    rows.append(run_one(model, inputs, args.variant, aid, repeat, dest/'validation'/args.variant))
                    save(dest/f'validation_{args.variant}.json',rows)
            save(dest/f'validation_{args.variant}_metadata.json',dict(**load,variant=args.variant,
                rule='ems_numeric_v1',notes='K/JE: three seeds; other four recordings: one run. Times are exploratory, not the existing formal timing benchmark.'))
        else:
            rows=[]
            for variant in VARIANTS:
                for aid in ('k','je'):
                    rows.append(run_one(model,inputs,variant,aid,1,dest/'screening'/variant))
                    save(dest/'screening.json',rows)
            save(dest/'metadata.json',dict(**load,variants=VARIANTS,
                focus_recordings=['k','je'],device='cpu',precision='FP32',threads=4,
                temperature_seed_policy='20261102 + manifest index * 100 + repeat - 1',
                notes='Development comparison on two known failure cases; other recordings are checked separately. Original outputs and scoring rules are unchanged.'))


if __name__=='__main__':
    main()
