# asr

Convert Vietnamese speech to text (automatic speech recognition).

!!! note "Requires Additional Setup"
    This function requires extra dependencies:
    ```bash
    pip install "underthesea[voice-asr]"
    ```
    The model (about 1.6 GB by default) is downloaded from Hugging Face on first use.

## Usage

```python
from underthesea.pipeline.asr import asr

asr("sound.wav")
# 'Hà Nội là thủ đô của Việt Nam.'
```

## Function Signature

```python
def asr(audio, model: str = "openai/whisper-large-v3-turbo", device: str | None = None) -> str
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `audio` | path, file object or `tuple[int, np.ndarray]` | | Audio file (WAV, FLAC, OGG, MP3), or a `(sample_rate, samples)` tuple |
| `model` | `str` | `"openai/whisper-large-v3-turbo"` | Hugging Face id or local path of a Whisper model |
| `device` | `str` | `None` | Torch device. By default the first GPU if available, otherwise the CPU |

## Returns

| Type | Description |
|------|-------------|
| `str` | The transcribed text |

## Examples

### Command Line Usage

```bash
underthesea asr sound.wav
underthesea asr sound.wav --model openai/whisper-small
```

### Transcribing the Output of `tts`

```python
from underthesea.pipeline.asr import asr
from underthesea.pipeline.tts import tts

asr(tts("Hà Nội là thủ đô của Việt Nam"))
```

### Using PhoWhisper

[PhoWhisper](https://huggingface.co/vinai/PhoWhisper-large) is a family of Whisper models fine-tuned for Vietnamese. Access to it is restricted: request access on its Hugging Face page, then run `hf auth login`.

```python
asr("sound.wav", model="vinai/PhoWhisper-large")
```

## Notes

- Audio is converted to 16 kHz mono automatically
- Smaller models are faster but less accurate
- The most recently used model stays in memory, so later calls are faster
- Whisper may produce made-up text for audio that contains no speech
