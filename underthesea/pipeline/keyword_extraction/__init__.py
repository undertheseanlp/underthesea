from collections import Counter, defaultdict
from math import log2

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
    Collect the count, surface form and first position of each candidate.

    Single nouns are always candidates. A phrase is a candidate only if it is
    repeated, and its words are then not counted again as shorter candidates.
    """
    used = [[False] * len(run) for run in runs]
    counts = Counter()
    forms = defaultdict(Counter)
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
            first_seen[key] = free[0][:2]
    surfaces = {key: counter.most_common(1)[0][0] for key, counter in forms.items()}
    return counts, surfaces, first_seen


def extract_keywords(text, top_k=10, return_scores=False):
    """
    Vietnamese keyword extraction

    Keywords are the nouns and repeated noun phrases of the text, ranked by
    frequency and length. No training corpus or extra model is needed.

    Parameters
    ==========

    text: str
        Raw text, one or more sentences
    top_k: int, optional
        Maximum number of keywords to return, None to return all of them
    return_scores: bool
        True to return (keyword, score) tuples. Defaults to False.

    Returns
    =======
    keywords: list of str, or list of tuple with keyword, score
        most important keywords first
    Examples
    --------
    >>> from underthesea import extract_keywords
    >>> text = "Mỗi đội có 11 cầu thủ. Các cầu thủ đưa bóng vào khung thành của đội đối địch."
    >>> extract_keywords(text, top_k=2)
    ['cầu thủ', 'đội']
    """
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be None or a non-negative integer")

    counts, surfaces, first_seen = _count_candidates(_noun_runs(text))
    # Words with more syllables are more specific, so they weigh more
    scores = {
        key: count * log2(1 + len(key.split()))
        for key, count in counts.items()
    }
    ranked = sorted(scores, key=lambda key: (-scores[key], first_seen[key]))[:top_k]
    keywords = [(surfaces[key], scores[key]) for key in ranked]
    if return_scores:
        return keywords
    return [keyword for keyword, _ in keywords]
