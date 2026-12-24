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
