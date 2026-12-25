# -*- coding: utf-8 -*-
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from underthesea import classify


class TestPromptClassify(TestCase):
    def test_prompt_1(self):
        text = "HLV ngoại đòi gần tỷ mỗi tháng dẫn dắt tuyển Việt Nam"
        actual = classify(text, model='prompt')
        expected = "Thể thao"
        self.assertEqual(actual, expected)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"})
    def test_prompt_request(self):
        message = SimpleNamespace(content=" Thể thao\n")
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        text = "HLV ngoại đòi gần tỷ mỗi tháng dẫn dắt tuyển Việt Nam"
        with patch(
            "openai.resources.chat.completions.Completions.create", return_value=response
        ) as create:
            actual = classify(text, model='prompt')
        self.assertEqual(actual, "Thể thao")
        self.assertIn(text, create.call_args.kwargs["messages"][1]["content"])

    def _requested_model(self, env=None, **kwargs):
        message = SimpleNamespace(content="Thể thao")
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), patch(
            "openai.resources.chat.completions.Completions.create", return_value=response
        ) as create:
            os.environ.pop("UNDERTHESEA_OPENAI_MODEL", None)
            os.environ.update(env or {})
            classify("abc", model='prompt', **kwargs)
        return create.call_args.kwargs["model"]

    def test_llm_model_default(self):
        self.assertEqual(self._requested_model(), "gpt-5.6-terra")

    def test_llm_model_env(self):
        env = {"UNDERTHESEA_OPENAI_MODEL": "env-model"}
        self.assertEqual(self._requested_model(env), "env-model")

    def test_llm_model_argument_overrides_env(self):
        env = {"UNDERTHESEA_OPENAI_MODEL": "env-model"}
        self.assertEqual(self._requested_model(env, llm_model="my-model"), "my-model")

    def test_llm_model_requires_prompt(self):
        with self.assertRaises(ValueError):
            classify("abc", llm_model="my-model")
