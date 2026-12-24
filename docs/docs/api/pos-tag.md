# pos_tag

Label words with their part-of-speech tags.

## Usage

```python
from underthesea import pos_tag

text = "Chợ thịt chó nổi tiếng ở Sài Gòn bị truy quét"
tagged = pos_tag(text)
print(tagged)
# [('Chợ', 'N'), ('thịt', 'N'), ('chó', 'N'), ('nổi tiếng', 'A'),
#  ('ở', 'E'), ('Sài Gòn', 'Np'), ('bị', 'V'), ('truy quét', 'V')]
```

## Function Signature

```python
def pos_tag(
    sentence: str,
    format: str = None,
    model: str = None,
    restore_diacritics: bool = False
) -> list[tuple[str, str]]
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sentence` | `str` | | The input text to tag |
| `format` | `str` | `None` | Output format (currently only `None` supported) |
| `model` | `str` | `None` | Model to use: `None` (default), `"v2.0"` or `"tre-1"` |
| `restore_diacritics` | `bool` | `False` | Restore Vietnamese diacritics first, for text written without them (see [restore_diacritics](restore-diacritics.md)) |

## Returns

| Type | Description |
|------|-------------|
| `list[tuple[str, str]]` | List of (word, POS tag) tuples |

## POS Tags

| Tag | Description | Example |
|-----|-------------|---------|
| `N` | Noun | chợ, thịt, chó |
| `Np` | Proper noun | Sài Gòn, Việt Nam |
| `V` | Verb | bị, truy quét |
| `A` | Adjective | nổi tiếng, đẹp |
| `P` | Pronoun | tôi, bạn, nó |
| `R` | Adverb | rất, đang, sẽ |
| `E` | Preposition | ở, trong, trên |
| `C` | Conjunction | và, hoặc, nhưng |
| `M` | Number | một, hai, ba |
| `L` | Determiner | các, những, mọi |
| `X` | Unknown | - |
| `CH` | Punctuation | . , ? ! |

### Universal POS tags (`model="tre-1"`)

[Tre-1](https://huggingface.co/undertheseanlp/tre-1) returns [Universal POS tags](https://universaldependencies.org/u/pos/) instead of the tags above.

| Tag | Description | Tag | Description |
|-----|-------------|-----|-------------|
| `ADJ` | Adjective | `NUM` | Numeral |
| `ADP` | Adposition | `PART` | Particle |
| `ADV` | Adverb | `PRON` | Pronoun |
| `AUX` | Auxiliary | `PROPN` | Proper noun |
| `CCONJ` | Coordinating conjunction | `PUNCT` | Punctuation |
| `DET` | Determiner | `SCONJ` | Subordinating conjunction |
| `INTJ` | Interjection | `VERB` | Verb |
| `NOUN` | Noun | `X` | Other |

## Examples

### Basic Usage

```python
from underthesea import pos_tag

text = "Chợ thịt chó nổi tiếng ở Sài Gòn bị truy quét"
tagged = pos_tag(text)
for word, tag in tagged:
    print(f"{word}: {tag}")
# Chợ: N
# thịt: N
# chó: N
# nổi tiếng: A
# ở: E
# Sài Gòn: Np
# bị: V
# truy quét: V
```

### Universal POS Tags

```python
from underthesea import pos_tag

pos_tag("Tôi yêu Việt Nam", model="tre-1")
# [('Tôi', 'PRON'), ('yêu', 'VERB'), ('Việt Nam', 'PROPN')]
```

### Filtering by POS Tag

```python
text = "Tôi yêu Việt Nam vì Việt Nam rất đẹp"
tagged = pos_tag(text)

# Get all nouns
nouns = [word for word, tag in tagged if tag in ('N', 'Np')]
print(nouns)
# ['Việt Nam', 'Việt Nam']

# Get all verbs
verbs = [word for word, tag in tagged if tag == 'V']
print(verbs)
# ['yêu']
```

### Text Without Diacritics

For text typed without diacritics, set `restore_diacritics=True`. The
diacritics are restored, the text is segmented, and then it is tagged:

```python
pos_tag("lap trinh vien tri tue nhan tao", restore_diacritics=True)
# [('lập trình viên', 'N'), ('trí tuệ', 'N'), ('nhân tạo', 'A')]
```

### Processing Multiple Sentences

```python
sentences = [
    "Hà Nội là thủ đô của Việt Nam",
    "Thành phố Hồ Chí Minh là thành phố lớn nhất"
]

for sentence in sentences:
    tagged = pos_tag(sentence)
    print(tagged)
```

## Notes

- Word segmentation is performed automatically before POS tagging
- The default model is trained on Vietnamese treebank data
- Tre-1 is a CRF model trained on [UDD-1](https://huggingface.co/datasets/undertheseanlp/UDD-1), with 95.9% accuracy on its test set (gold word segmentation)
- Proper nouns (Np) include names, locations, organizations
