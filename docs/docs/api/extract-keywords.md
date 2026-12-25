# extract_keywords

Extract the most important keywords of a Vietnamese text.

## Usage

```python
from underthesea import extract_keywords

text = "Mỗi đội có 11 cầu thủ. Các cầu thủ đưa bóng vào khung thành của đội đối địch."
extract_keywords(text, top_k=2)
# ['cầu thủ', 'khung thành']
```

## Function Signature

```python
def extract_keywords(
    text: str,
    top_k: int | None = 10,
    return_scores: bool = False,
    idf_path: str | None = None
) -> list[str] | list[tuple[str, float]]
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `text` | `str` | | The input text, one or more sentences |
| `top_k` | `int \| None` | `10` | Maximum number of keywords, `None` for all of them |
| `return_scores` | `bool` | `False` | Return `(keyword, score)` tuples |
| `idf_path` | `str \| None` | `None` | IDF file that replaces the default table |

## Returns

| Type | Description |
|------|-------------|
| `list[str]` | Keywords, most important first |
| `list[tuple[str, float]]` | Keywords with their scores, when `return_scores=True` |

## Custom IDF

IDF (inverse document frequency) tells how rare a word is in general, so that
common words rank lower. The default table comes from 60,000 Vietnamese Wikipedia
articles. For text of a specific domain, pass your own file, with a word and its
IDF on each line:

```
công ty 1.52
cổ phiếu 4.87
```

```python
extract_keywords(text, idf_path="finance_idf.txt")
```

Words missing from the file get the median IDF of the file. A file is read once
per process.

## Notes

- Candidates are the nouns found by `pos_tag`, and noun phrases that occur at
  least twice, such as "trí tuệ nhân tạo". Generic nouns ("người", "khi", "việc")
  are skipped.
- The score is `frequency × sqrt(IDF) × log2(1 + number of syllables)`. The IDF
  of a phrase is that of its rarest word. Scores are only comparable within one text.
- Results are better on a paragraph or more than on a single sentence, where few
  words are repeated.
- The default IDF table is derived from
  [UVW-2026](https://huggingface.co/datasets/undertheseanlp/UVW-2026)
  (Vietnamese Wikipedia, CC BY-SA 4.0) by `extensions/labs/keyword_extraction/build_idf.py`.
