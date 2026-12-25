import json
import mmap
import re
import unicodedata
from functools import cached_property
from os.path import dirname, join

from underthesea.util.singleton import Singleton


@Singleton
class Dictionary:
    def __init__(self):
        """ contains 13k words in this version
        """
        import pickle

        filepath = join(dirname(__file__), "dictionary.data")
        with open(filepath, "rb") as f:
            self.words = pickle.load(f)

    def lookup(self, text):
        if text in self.words:
            return self.words[text]
        return None


def _normalize(word):
    return " ".join(unicodedata.normalize("NFC", word).split())


# The word of a line of data.jsonl, as a JSON string
_WORD = re.compile(rb'\{"word": ("[^"\\]*(?:\\.[^"\\]*)*")')


def _find(data, word):
    """Binary search for a word in data.jsonl, which is sorted by word in code point order"""
    low, high = 0, len(data)
    while low < high:
        # The line which contains the middle byte
        middle = (low + high) // 2
        start = data.rfind(b"\n", low, middle) + 1 or low
        end = data.find(b"\n", middle, high) + 1 or high
        found = json.loads(_WORD.match(data[start:end]).group(1))
        if found == word:
            return json.loads(data[start:end])
        if found < word:
            low = end
        else:
            high = start
    return None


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
        self._path = join(folder, "data.jsonl")
        with open(join(folder, "VERSION"), encoding="utf-8") as f:
            self.version = f.read().strip()

    @cached_property
    def words(self):
        """All entries by word. This loads the whole file, `lookup` and `search` do not need it"""
        with open(self._path, encoding="utf-8") as f:
            entries = [json.loads(line) for line in f]
        return {entry["word"]: entry for entry in entries}

    def lookup(self, text):
        """Return the entry of a word, or None. Falls back to the lowercase word"""
        word = _normalize(text)
        if "words" in self.__dict__:
            return self.words.get(word) or self.words.get(word.lower())
        with open(self._path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _find(data, word) or _find(data, word.lower())

    def search(self, text, limit=10):
        """Return words which contain all of `text` as whole syllables, shortest first"""
        query = f" {_normalize(text).lower()} "
        if "words" in self.__dict__:
            words = self.words
        else:
            with open(self._path, "rb") as f:
                words = json.loads(b"[" + b",".join(_WORD.findall(f.read())) + b"]")
        matches = [word for word in words if query in f" {word.lower()} "]
        return sorted(matches, key=lambda word: (len(word), word))[:limit]
