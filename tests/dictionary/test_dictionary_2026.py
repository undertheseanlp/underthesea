import re
import unicodedata
from pathlib import Path
from unittest import TestCase

import underthesea.dictionary
from underthesea.dictionary import Dictionary, Dictionary2026

FOLDER = Path(underthesea.dictionary.__file__).parent / "uvd_2026"


class TestDictionary2026(TestCase):
    def setUp(self):
        self.dictionary = Dictionary2026.Instance()

    def test_lookup(self):
        for word in ["nhúng chàm", "chàng trai", "cô gái"]:
            entry = self.dictionary.lookup(word)
            self.assertEqual(word, entry["word"])
            self.assertTrue(entry["senses"][0]["definition"])
        self.assertIsNone(self.dictionary.lookup("không có từ này"))

    def test_lookup_normalizes_text(self):
        entry = self.dictionary.lookup("chàng trai")
        self.assertEqual(entry, self.dictionary.lookup("  Chàng   trai "))
        self.assertEqual(entry, self.dictionary.lookup(unicodedata.normalize("NFD", "chàng trai")))

    def test_search(self):
        self.assertIn("nhúng chàm", self.dictionary.search("chàm", limit=100))
        self.assertEqual(3, len(self.dictionary.search("chàm", limit=3)))

    def test_contains_previous_dictionary(self):
        self.assertEqual(set(), set(Dictionary.Instance().words) - set(self.dictionary.words))

    def test_version(self):
        self.assertRegex(self.dictionary.version, re.compile(r"^2026\.\d+\.\d+$"))
        changelog = (FOLDER / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertEqual(self.dictionary.version, re.search(r"## \[(.+?)\]", changelog).group(1))

    def test_entries(self):
        words = list(self.dictionary.words)
        self.assertEqual(sorted(words), words)
        for word, entry in self.dictionary.words.items():
            self.assertLessEqual({"word", "sources", "senses"}, set(entry))
            for sense in entry["senses"]:
                self.assertLessEqual({"pos", "sub_pos", "definition", "example"}, set(sense), word)
                for related in sense.get("synonyms", []) + sense.get("antonyms", []):
                    self.assertIn(related, self.dictionary.words, word)
                    self.assertNotEqual(word, related)

    def test_model_definitions_are_marked(self):
        for word, entry in self.dictionary.words.items():
            marked = any(sense.get("origin") == "model" for sense in entry["senses"])
            self.assertEqual(marked, "underthesea-model" in entry["sources"], word)

    def test_reviewed_words(self):
        entry = self.dictionary.lookup("xảy ra")
        self.assertIn("underthesea", entry["sources"])
        self.assertNotIn("origin", entry["senses"][0])
        for word in ["trường đại học", "ôtô"]:
            self.assertIsNone(self.dictionary.lookup(word))
