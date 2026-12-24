# dependency_parse

Analyze the grammatical structure and dependencies between words.

!!! note "Requires Deep Learning"
    This function requires the deep learning dependencies:
    ```bash
    pip install "underthesea[deep]"
    ```

## Usage

```python
from underthesea import dependency_parse

text = "Tối 29/11, Việt Nam thêm 2 ca mắc Covid-19"
result = dependency_parse(text)
print(result)
# [('Tối', 5, 'obl:tmod'),
#  ('29/11', 1, 'flat:date'),
#  (',', 1, 'punct'),
#  ('Việt Nam', 5, 'nsubj'),
#  ('thêm', 0, 'root'),
#  ('2', 7, 'nummod'),
#  ('ca', 5, 'obj'),
#  ('mắc', 7, 'nmod'),
#  ('Covid-19', 8, 'nummod')]
```

## Function Signature

```python
def dependency_parse(
    text: str | list[str],
    batch_size: int = 5000,
    buckets: int = 8,
    model: str | None = None,
) -> list[tuple[str, int, str]] | list[list[tuple[str, int, str]]]
```

## Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `text` | `str` or `list[str]` | A sentence, or a list of sentences, to parse |
| `batch_size` | `int` | Number of tokens per batch |
| `buckets` | `int` | Number of length buckets used for batching |
| `model` | `str` | Name, URL or path of the parser. Default: the released `vi-dp-v1a1` model |

## Returns

| Type | Description |
|------|-------------|
| `list[tuple[str, int, str]]` | List of (word, head_index, relation) tuples |

Each tuple contains:

- `word`: The word token
- `head_index`: Index of the head word (0 = root)
- `relation`: The dependency relation type

## Dependency Relations

| Relation | Description |
|----------|-------------|
| `root` | Root of the sentence |
| `nsubj` | Nominal subject |
| `obj` | Object |
| `obl` | Oblique nominal |
| `obl:tmod` | Temporal modifier |
| `amod` | Adjectival modifier |
| `nmod` | Nominal modifier |
| `nummod` | Numeric modifier |
| `punct` | Punctuation |
| `flat:date` | Flat date expression |
| `compound` | Compound word |

## Examples

### Basic Usage

```python
from underthesea import dependency_parse

text = "Tối 29/11, Việt Nam thêm 2 ca mắc Covid-19"
result = dependency_parse(text)

for i, (word, head, rel) in enumerate(result, 1):
    print(f"{i}\t{word}\t{head}\t{rel}")
# 1    Tối         5    obl:tmod
# 2    29/11       1    flat:date
# 3    ,           1    punct
# 4    Việt Nam    5    nsubj
# 5    thêm        0    root
# 6    2           7    nummod
# 7    ca          5    obj
# 8    mắc         7    nmod
# 9    Covid-19    8    nummod
```

### Finding the Root

```python
text = "Tôi yêu Việt Nam"
result = dependency_parse(text)

root = [(i, word) for i, (word, head, rel) in enumerate(result, 1) if rel == 'root']
print(f"Root: {root}")
# Root: [(2, 'yêu')]
```

### Finding Subjects and Objects

```python
text = "Sinh viên đọc sách ở thư viện"
result = dependency_parse(text)

subjects = [word for word, head, rel in result if rel == 'nsubj']
objects = [word for word, head, rel in result if rel == 'obj']

print(f"Subjects: {subjects}")
print(f"Objects: {objects}")
```

### Training a PhoBERT Parser

A parser can use [PhoBERT](https://huggingface.co/vinai/phobert-base) features instead of the
default character features. Train it on a corpus in CoNLL-X format, then pass its path as `model`:

```python
from underthesea import dependency_parse
from underthesea.datasets.vlsp2020_dp import VLSP2020_DP
from underthesea.trainers import ParserTrainer

trainer = ParserTrainer(VLSP2020_DP(), feat='bert', bert='vinai/phobert-base')
trainer.train(output_dir='./models/vi-dp-phobert', max_epochs=100)

dependency_parse("Tôi yêu Việt Nam", model='./models/vi-dp-phobert')
```

PhoBERT itself is kept frozen; the layers on top of it are trained. No pretrained PhoBERT parser
is released yet.

## Notes

- This function uses a transformer-based model
- First call may take longer due to model loading
- Requires significant memory for the deep learning model
