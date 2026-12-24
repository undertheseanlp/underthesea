# extract_keywords

Extract the most important keywords of a Vietnamese text.

## Usage

```python
from underthesea import extract_keywords

text = "Mỗi đội có 11 cầu thủ. Các cầu thủ đưa bóng vào khung thành của đội đối địch."
extract_keywords(text, top_k=2)
# ['cầu thủ', 'đội']
```

## Function Signature

```python
def extract_keywords(
    text: str,
    top_k: int | None = 10,
    return_scores: bool = False
) -> list[str] | list[tuple[str, float]]
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `text` | `str` | | The input text, one or more sentences |
| `top_k` | `int \| None` | `10` | Maximum number of keywords, `None` for all of them |
| `return_scores` | `bool` | `False` | Return `(keyword, score)` tuples |

## Returns

| Type | Description |
|------|-------------|
| `list[str]` | Keywords, most important first |
| `list[tuple[str, float]]` | Keywords with their scores, when `return_scores=True` |

## Notes

- Candidates are the nouns found by `pos_tag`, and noun phrases that occur at
  least twice, such as "trí tuệ nhân tạo". Generic nouns ("người", "khi", "việc")
  are skipped.
- The score is the frequency of the candidate multiplied by
  `log2(1 + number of syllables)`. Scores are only comparable within one text.
- Only the input text is used, without a reference corpus, so results are better
  on a paragraph or more than on a single sentence, where few words are repeated.
