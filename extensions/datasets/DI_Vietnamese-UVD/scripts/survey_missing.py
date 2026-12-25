"""Survey the 2026 entries which have no definition: category and usage frequency.

    python scripts/survey_missing.py UTS_WTK_FOLDER OUTPUT.tsv

UTS_WTK_FOLDER contains the *.txt files of https://huggingface.co/datasets/undertheseanlp/UTS_WTK (data/large).
Frequency counts syllable sequences, the word segmentation labels are only reported as a hint (`segmented`),
because they were produced by an older model.
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "underthesea" / "dictionary" / "uvd_2026" / "data.jsonl"
FOLKS = Path(__file__).resolve().parents[2] / "DI_Vietnamese-VFD" / "corpus" / "folks.txt"

TONES = "\u0300\u0301\u0303\u0309\u0323"
VOWELS = "aăâeêioôơuưy"
SYLLABLE = re.compile(
    r"^(b|ch|c|d|đ|gh|gi|g|h|kh|k|l|m|ngh|ng|nh|n|ph|p|qu|r|s|th|tr|t|v|x)?"
    rf"[{VOWELS}]{{1,3}}(ch|c|m|ng|nh|n|p|t)?$"
)


def split_tone(syllable):
    """Return the syllable without its tone mark, and the tone mark"""
    text = unicodedata.normalize("NFD", syllable)
    tone = "".join(c for c in text if c in TONES)
    return unicodedata.normalize("NFC", "".join(c for c in text if c not in TONES)), tone


def spelling_key(word):
    """Same key for spellings which only differ in tone position (hoà, hòa), i/y (kĩ, kỹ) or hyphens"""
    keys = []
    for syllable in word.replace("-", " ").split():
        base, tone = split_tone(syllable)
        base = re.sub(r"^(h|k|l|m|qu|s|t|v)y$", r"\1i", base)
        keys.append(base + tone)
    return " ".join(keys)


def is_vietnamese(word):
    return all(SYLLABLE.match(split_tone(s.lower())[0]) for s in word.replace("-", " ").split())


def classify(word, defined, defined_keys, folks):
    if re.search(r"[:*_\u3400-\u9fff]|\.\.\.|…", word) or not re.search(r"[^\W\d_]", word) or len(word) == 1:
        return "junk"
    if word.lower() in defined and word != word.lower():
        return "case_variant"
    if word == word.lower() and spelling_key(word) in defined_keys:
        return "spelling_variant"
    if word != word.lower():
        return "proper_name"
    if len(word.split()) >= 4 or (len(word.split()) == 3 and word in folks):
        return "idiom_or_phrase"
    if "-" in word or not is_vietnamese(word):
        return "term_or_loanword"
    return "syllable" if len(word.split()) == 1 else "compound"


def read_sentences(folder):
    for path in sorted(Path(folder).glob("*.txt")):
        tokens = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    token, label = line.rstrip("\n").split("\t")[:2]
                    tokens.append((unicodedata.normalize("NFC", token), label[0]))
                elif tokens:
                    yield tokens
                    tokens = []
        if tokens:
            yield tokens


def count(folder, words):
    lengths = defaultdict(set)
    for word in words:
        lengths[word.split()[0]].add(len(word.split()))
    frequency, segmented, total = Counter(), Counter(), 0
    for tokens in read_sentences(folder):
        total += len(tokens)
        texts, labels = [t for t, _ in tokens], [label for _, label in tokens] + ["B"]
        lower = [t.lower() for t in texts]
        for i in range(len(texts)):
            for source in {texts[i], lower[i]}:
                for n in lengths.get(source, ()):
                    # A cased entry matches its exact case, a lowercase entry matches any case
                    match = {" ".join(texts[i:i + n]), " ".join(lower[i:i + n])} & words if i + n <= len(texts) else ()
                    for word in match:
                        if word.split()[0] != source:
                            continue
                        frequency[word] += 1
                        if labels[i] == "B" and set(labels[i + 1:i + n]) <= {"I"} and labels[i + n] == "B":
                            segmented[word] += 1
    return frequency, segmented, total


def main(folder, output):
    with open(DATA, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f]
    defined = {e["word"] for e in entries if e["senses"]}
    defined_keys = {spelling_key(word) for word in defined}
    folks = unicodedata.normalize("NFC", FOLKS.read_text(encoding="utf-8")).lower()
    missing = {e["word"]: classify(e["word"], defined, defined_keys, folks) for e in entries if not e["senses"]}
    frequency, segmented, total = count(folder, set(missing))

    with open(output, "w", encoding="utf-8", newline="\n") as f:
        f.write("word\tcategory\tfrequency\tsegmented\n")
        for word in sorted(missing, key=lambda w: (-frequency[w], w)):
            f.write(f"{word}\t{missing[word]}\t{frequency[word]}\t{segmented[word]}\n")
    print("Syllables in the corpus:", total)
    print("category\tentries\tfrequency>=1\tfrequency>=10\tfrequency>=100")
    for category, n in Counter(missing.values()).most_common():
        counts = [frequency[w] for w in missing if missing[w] == category]
        print(category, n, *(sum(c >= k for c in counts) for k in (1, 10, 100)), sep="\t")


if __name__ == "__main__":
    main(*sys.argv[1:])
