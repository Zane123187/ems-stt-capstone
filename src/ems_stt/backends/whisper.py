"""Official OpenAI Whisper, local CPU baseline."""
import time
import math
import torch
import whisper

def decoding_settings(config):
    """Resolve optional controls without changing the original baseline defaults."""
    temperature = config.get('temperature', 0.0)
    values = temperature if isinstance(temperature, (list, tuple)) else [temperature]
    if not values or any(isinstance(t, bool) or not isinstance(t, (int, float))
                         or not math.isfinite(t) or not 0 <= t <= 1 for t in values):
        raise ValueError('temperature must be a number or nonempty list of numbers between 0 and 1')
    context = config.get('condition_on_previous_text', True)
    if not isinstance(context, bool):
        raise ValueError('condition_on_previous_text must be true or false')
    return dict(language=config['language'], task='transcribe', fp16=False,
                temperature=tuple(values) if isinstance(temperature, (list, tuple)) else temperature,
                verbose=False, condition_on_previous_text=context)


def transcribe(audio, config, model_dir):
    options = decoding_settings(config)
    torch.set_num_threads(config['threads'])
    start = time.perf_counter()
    model = whisper.load_model(config['model'], device='cpu', download_root=str(model_dir))
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    result = model.transcribe(audio, **options)
    elapsed = time.perf_counter() - start
    return result, load_seconds, elapsed
