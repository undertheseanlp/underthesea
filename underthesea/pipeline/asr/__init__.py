from functools import lru_cache
from math import gcd

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
SAMPLE_RATE = 16_000
# Whisper sees 30 seconds at a time; longer audio needs timestamp-based decoding.
_WINDOW_SECONDS = 30

_INSTALL_HINT = (
    "Speech recognition requires extra dependencies. "
    "Install them with: pip install underthesea[voice-asr]"
)


def _load_audio(audio):
    """Return mono float32 samples at 16 kHz."""
    import numpy as np

    if isinstance(audio, tuple):
        sample_rate, samples = audio
        samples = np.asarray(samples)
        if np.issubdtype(samples.dtype, np.signedinteger):
            samples = samples / (np.iinfo(samples.dtype).max + 1)
        elif not np.issubdtype(samples.dtype, np.floating):
            raise ValueError(f"Unsupported audio dtype '{samples.dtype}'")
    else:
        try:
            import soundfile as sf
        except ImportError as err:
            raise ImportError(_INSTALL_HINT) from err
        samples, sample_rate = sf.read(audio)

    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    elif samples.ndim != 1:
        raise ValueError("Audio must have shape (samples,) or (samples, channels)")

    if sample_rate != SAMPLE_RATE and len(samples):
        try:
            from scipy.signal import resample_poly
        except ImportError as err:
            raise ImportError(_INSTALL_HINT) from err
        divisor = gcd(int(sample_rate), SAMPLE_RATE)
        samples = resample_poly(
            samples, SAMPLE_RATE // divisor, int(sample_rate) // divisor
        )
    return samples.astype(np.float32)


@lru_cache(maxsize=1)
def _load_recognizer(model, device):
    try:
        import torch
        from transformers import pipeline
    except ImportError as err:
        raise ImportError(_INSTALL_HINT) from err

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return pipeline("automatic-speech-recognition", model=model, device=device)


def asr(audio, model=DEFAULT_MODEL, device=None):
    """
    Transcribe Vietnamese speech to text.

    Parameters
    ----------
    audio : str, path-like, file-like or tuple
        Audio file (WAV, FLAC, OGG, MP3), or a ``(sample_rate, samples)`` tuple
        such as the one returned by ``tts``
    model : str
        Hugging Face id or local path of a Whisper model
    device : str, optional
        Torch device. Default: the first GPU if available, otherwise the CPU

    Returns
    -------
    str
        Transcribed text

    Examples
    --------
    >>> from underthesea.pipeline.asr import asr
    >>> asr("sound.wav")
    'Hà Nội là thủ đô của Việt Nam.'
    """
    samples = _load_audio(audio)
    if len(samples) == 0:
        return ""
    recognizer = _load_recognizer(model, device)
    result = recognizer(
        {"raw": samples, "sampling_rate": SAMPLE_RATE},
        return_timestamps=len(samples) > _WINDOW_SECONDS * SAMPLE_RATE,
        generate_kwargs={"language": "vi", "task": "transcribe"},
    )
    return result["text"].strip()
