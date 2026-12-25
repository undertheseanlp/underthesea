import json
import pickle
import unicodedata
from os.path import dirname, join

from underthesea.util.singleton import Singleton


@Singleton
class Dictionary:
    def __init__(self):
        """ contains 13k words in this version
        """
        filepath = join(dirname(__file__), "dictionary.data")
        with open(filepath, "rb") as f:
            self.words = pickle.load(f)

    def lookup(self, text):
        if text in self.words:
            return self.words[text]
        return None


def _normalize(word):
    return " ".join(unicodedata.normalize("NFC", word).split())


@Singleton
class Dictionary2026:
    """Underthesea Vietnamese Dictionary 2026, see uvd_2026/README.md

    Examples:

        >>> from underthesea.dictionary import Dictionary2026
        >>> dictionary = Dictionary2026.Instance()
        >>> dictionary.lookup("nhúng chàm")["senses"][0]["definition"]
        'trót dính líu vào việc xấu hoặc phạm pháp, khó rũ bỏ được'
    """

    def __init__(self):
        folder = join(dirname(__file__), "uvd_2026")
        with open(join(folder, "VERSION"), encoding="utf-8") as f:
            self.version = f.read().strip()
        with open(join(folder, "data.jsonl"), encoding="utf-8") as f:
            entries = [json.loads(line) for line in f]
        self.words = {entry["word"]: entry for entry in entries}

    def lookup(self, text):
        """Return the entry of a word, or None. Falls back to the lowercase word"""
        word = _normalize(text)
        return self.words.get(word) or self.words.get(word.lower())

    def search(self, text, limit=10):
        """Return words which contain all of `text` as whole syllables, shortest first"""
        query = f" {_normalize(text).lower()} "
        matches = [word for word in self.words if query in f" {word.lower()} "]
        return sorted(matches, key=lambda word: (len(word), word))[:limit]
