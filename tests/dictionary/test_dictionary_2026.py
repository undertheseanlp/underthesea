import json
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

    def test_lookup_and_search_do_not_load_words(self):
        # A new instance, because the singleton may have loaded its words already
        dictionary = Dictionary2026._decorated()
        lines = (FOLDER / "data.jsonl").read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        # `lookup` is a binary search
        words = [entry["word"] for entry in entries]
        self.assertEqual(sorted(words), words)
        for entry in entries[:3] + entries[::500] + entries[-3:]:
            self.assertEqual(entry, dictionary.lookup(entry["word"]))
            self.assertIsNone(dictionary.lookup(entry["word"] + " zzz"))
        for text in ["", "\0", "\U0010ffff"]:
            self.assertIsNone(dictionary.lookup(text))
        found = dictionary.search("không", limit=50)
        self.assertNotIn("words", vars(dictionary))
        self.assertEqual(len(entries), len(dictionary.words))
        self.assertEqual(found, dictionary.search("không", limit=50))
