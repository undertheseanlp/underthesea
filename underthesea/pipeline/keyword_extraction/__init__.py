from collections import Counter, defaultdict
from functools import lru_cache
from math import log2, sqrt
from os.path import abspath, dirname, join
from statistics import median

# Built from Vietnamese Wikipedia by extensions/labs/keyword_extraction/build_idf.py
DEFAULT_IDF_PATH = join(dirname(__file__), "idf.txt")
MAX_PHRASE_WORDS = 4
NOUN_TAGS = {"N", "Np", "Ny"}

# Words tagged as nouns that say little about the topic of a text:
# classifiers, pronouns, and generic words for time, place and quantity
GENERIC_NOUNS = frozenset(
    word.strip()
    for word in """
    ai, anh, bà, bạn, chị, cô, em, mình, người, nhau, ông, tôi, chúng ta, chúng tôi,
    bộ, bức, cái, chiếc, con, cuốn, cuộc, loại, nền, niềm, nỗi, quả, quyển, sự, tấm, tờ, vị, vụ,
    dịp, đợt, giờ, hôm, hôm nay, hôm qua, khi, lần, lúc, năm, năm ngoái, năm nay, ngày, nay, phút, tháng,
    thời gian, tuần, bên, chỗ, đầu, nơi, phía, trong, ngoài, trên, trước, sau,
    cách, điều, phần, số, thứ, việc, ngoại trừ
    """.split(",")
)


@lru_cache(maxsize=8)
def _load_idf(path):
    """Return the IDF of each word, and the median IDF for words not in the file"""
    idf = {}
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                word, value = line.rsplit(None, 1)
                value = float(value)
            except ValueError:
                value = -1
            if not 0 <= value < float("inf"):
                raise ValueError(f"{path}:{number}: expected a word and its IDF, got {line.strip()!r}")
            idf[word.lower()] = value
    if not idf:
        raise ValueError(f"{path}: no IDF values found")
    return idf, median(idf.values())


def _noun_runs(text):
    """Split text into runs of adjacent nouns, each optionally followed by adjectives"""
    from underthesea import pos_tag, sent_tokenize  # avoid circular import

    runs = []
    for sentence in sent_tokenize(text):
        run = []
        for i, (word, tag) in enumerate(pos_tag(sentence)):
            is_noun = (
                tag in NOUN_TAGS
                and word.lower() not in GENERIC_NOUNS
                and any(c.isalpha() for c in word)
            )
            if is_noun or (run and tag == "A"):
                starts_sentence = i == 0 and tag != "Np" and word[1:].islower()
                if starts_sentence:
                    # Probably capitalized only because it starts the sentence
                    word = word.lower()
                run.append((word, is_noun, starts_sentence))
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
    return runs


def _count_candidates(runs):
    """
    Collect the count, surface form, words and first position of each candidate.

    Single nouns are always candidates. A phrase is a candidate only if it is
    repeated, and its words are then not counted again as shorter candidates.
    """
    used = [[False] * len(run) for run in runs]
    counts = Counter()
    forms = defaultdict(Counter)
    words_of = {}
    first_seen = {}

    for size in range(MAX_PHRASE_WORDS, 0, -1):
        occurrences = defaultdict(list)
        for r, run in enumerate(runs):
            for start in range(len(run) - size + 1):
                if run[start][1] and not any(used[r][start:start + size]):
                    words = [word for word, _, _ in run[start:start + size]]
                    occurrences[" ".join(words).lower()].append((r, start, " ".join(words)))

        # The most frequent phrases claim their words first
        for key, places in sorted(occurrences.items(), key=lambda item: -len(item[1])):
            free = []
            next_free = (-1, 0)
            for r, start, form in places:
                overlaps_previous = r == next_free[0] and start < next_free[1]
                if not overlaps_previous and not any(used[r][start:start + size]):
                    free.append((r, start, form))
                    next_free = (r, start + size)
            if not free or (size > 1 and len(free) < 2):
                continue
            for r, start, form in free:
                used[r][start:start + size] = [True] * size
                counts[key] += 1
                # The casing at the start of a sentence is a guess: use it as a last resort
                forms[key][form] += 0 if runs[r][start][2] else 1
            r, start, _ = free[0]
            first_seen[key] = (r, start)
            words_of[key] = [word.lower() for word, _, _ in runs[r][start:start + size]]
    surfaces = {key: counter.most_common(1)[0][0] for key, counter in forms.items()}
    return counts, surfaces, words_of, first_seen


def extract_keywords(text, top_k=10, return_scores=False, idf_path=None):
    """
    Vietnamese keyword extraction

    Keywords are the nouns and repeated noun phrases of the text, ranked by
    frequency in the text, rarity in Vietnamese (IDF) and length.

    Parameters
    ==========

    text: str
        Raw text, one or more sentences
    top_k: int, optional
        Maximum number of keywords to return, None to return all of them
    return_scores: bool
        True to return (keyword, score) tuples. Defaults to False.
    idf_path: str, optional
        UTF-8 file with a word and its IDF on each line, to replace the default
        IDF table built from Vietnamese Wikipedia

    Returns
    =======
    keywords: list of str, or list of tuple with keyword, score
        most important keywords first
    Examples
    --------
    >>> from underthesea import extract_keywords
    >>> text = "Mỗi đội có 11 cầu thủ. Các cầu thủ đưa bóng vào khung thành của đội đối địch."
    >>> extract_keywords(text, top_k=2)
    ['cầu thủ', 'khung thành']
    """
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be None or a non-negative integer")

    idf, default_idf = _load_idf(abspath(idf_path or DEFAULT_IDF_PATH))
    counts, surfaces, words_of, first_seen = _count_candidates(_noun_runs(text))
    scores = {}
    for key, count in counts.items():
        # A phrase is as rare as its rarest word. The square root keeps rare words
        # that are mentioned once from outranking the topic of the text.
        rarity = sqrt(max(idf.get(word, default_idf) for word in words_of[key]))
        # Words with more syllables are more specific, so they weigh more
        scores[key] = count * rarity * log2(1 + len(key.split()))
    ranked = sorted(scores, key=lambda key: (-scores[key], first_seen[key]))[:top_k]
    keywords = [(surfaces[key], scores[key]) for key in ranked]
    if return_scores:
        return keywords
    return [keyword for keyword, _ in keywords]
