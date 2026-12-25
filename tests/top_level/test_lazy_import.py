import subprocess
import sys
from unittest import TestCase

import underthesea


def run(code):
    """Run in a new interpreter, where nothing of underthesea is imported yet"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


class TestLazyImport(TestCase):
    def check(self, code):
        result = run(code)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_all_names_are_available(self):
        self.check(
            "import underthesea\n"
            "for name in underthesea.__all__ + ['sentiment', '__version__']:\n"
            "    assert name in dir(underthesea)\n"
            "    getattr(underthesea, name)\n"
            "from underthesea import *\n"
            "assert callable(word_tokenize) and callable(ner)\n"
        )

    def test_each_name_is_importable_alone(self):
        # Another import must not be needed first, also when a process pool unpickles a function
        for name in underthesea.__all__:
            module = {**underthesea.required_imports, **underthesea.optional_imports}[name]
            with self.subTest(name=name):
                self.check(f"from underthesea import {name}")
                if getattr(underthesea, name) is not None:
                    self.check(f"from {module} import {name}")

    def test_nested_modules_are_available(self):
        self.check("import underthesea; underthesea.pipeline.word_tokenize.word_tokenize")

    def test_agent_is_not_replaced_by_subpackage(self):
        for first in ["import underthesea.agent", "from underthesea.agent import Agent", "pass"]:
            self.check(
                f"{first}\n"
                "from underthesea import agent\n"
                "import underthesea, types\n"
                "assert not isinstance(agent, types.ModuleType)\n"
                "assert underthesea.agent is agent\n"
            )

    def test_unknown_name(self):
        self.assertIn("AttributeError", run("import underthesea; underthesea.unknown").stderr)
        self.assertIn("ImportError", run("from underthesea import unknown").stderr)

    def test_dictionary_and_cli_do_not_load_the_pipeline(self):
        self.check(
            "import sys, underthesea.cli, underthesea.dictionary\n"
            "assert not {'underthesea.pipeline', 'requests', 'joblib', 'numpy'} & set(sys.modules)\n"
        )
