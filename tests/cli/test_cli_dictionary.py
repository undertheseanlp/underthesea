import json
from unittest import TestCase

from click.testing import CliRunner

from underthesea.cli import main


class TestCliDictionary(TestCase):
    def run_cli(self, *args):
        return CliRunner().invoke(main, ["dictionary", *args])

    def test_lookup(self):
        for args in [["nhúng chàm"], ["nhúng", "chàm"]]:
            result = self.run_cli(*args)
            self.assertEqual(0, result.exit_code)
            self.assertIn("[V]", result.output)

    def test_json(self):
        result = self.run_cli("--json", "cô gái")
        self.assertEqual("cô gái", json.loads(result.output)["word"])

    def test_not_found(self):
        self.assertEqual(1, self.run_cli("không có từ này").exit_code)

    def test_missing_word(self):
        self.assertEqual(2, self.run_cli().exit_code)

    def test_version(self):
        self.assertIn("2026.", self.run_cli("--version").output)
