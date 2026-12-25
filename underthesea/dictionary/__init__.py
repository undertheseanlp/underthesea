import json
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


def _replace_surrogates(text):
    """Command line arguments which are not UTF-8 have surrogates, which Rust strings can not have"""
    return "".join("\ufffd" if "\ud800" <= c <= "\udfff" else c for c in text)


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
        # Import here, because `Dictionary` does not need it
        from underthesea_core import Dictionary as CoreDictionary

        self._folder = join(dirname(__file__), "uvd_2026")
        self._core = CoreDictionary(self._folder)
        self.version = self._core.version

    def __len__(self):
        return len(self._core)

    @cached_property
    def words(self):
        """All entries by word. This loads the whole file, `lookup` and `search` do not need it"""
        with open(join(self._folder, "data.jsonl"), encoding="utf-8") as f:
            entries = [json.loads(line) for line in f]
        return {entry["word"]: entry for entry in entries}

    def lookup(self, text):
        """Return the entry of a word, or None. Falls back to the lowercase word"""
        entry = self._core.lookup(_replace_surrogates(text))
        return None if entry is None else json.loads(entry)

    def search(self, text, limit=10):
        """Return words which contain all of `text` as whole syllables, shortest first"""
        return self._core.search(_replace_surrogates(text), limit)
