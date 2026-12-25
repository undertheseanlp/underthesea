# -*- coding: utf-8 -*-
from unittest import TestCase
from underthesea import sent_tokenize


class TestSentTokenize(TestCase):
    def test_simple_1(self):
        text = ""
        actual = sent_tokenize(text)
        expected = []
        self.assertEqual(actual, expected)

    def test_simple_2(self):
        text = "hôm nay"
        actual = sent_tokenize(text)
        expected = [
            "hôm nay"
        ]
        self.assertEqual(actual, expected)

    def test_1(self):
        text = "Taylor cho biết lúc đầu cô cảm thấy ngại với cô bạn thân Amanda nhưng rồi mọi thứ trôi qua nhanh chóng. Amanda cũng thoải mái với mối quan hệ này."
        actual = sent_tokenize(text)
        expected = [
            "Taylor cho biết lúc đầu cô cảm thấy ngại với cô bạn thân Amanda nhưng rồi mọi thứ trôi qua nhanh chóng.",
            "Amanda cũng thoải mái với mối quan hệ này."
        ]
        self.assertEqual(actual, expected)

    def test_url_email_and_file_name(self):
        for text in [
            "Truy cập google.com để xem chi tiết.",
            "Liên hệ lan.nguyen@gmail.com để đăng ký.",
            "Mở tệp index.html rồi chạy.",
            "Xem tại https://vnexpress.net/tin-tuc?trang=2 nhé.",
        ]:
            self.assertEqual(sent_tokenize(text), [text])

    def test_no_space_after_period(self):
        actual = sent_tokenize("Xin chào.Tôi là Lan.")
        self.assertEqual(actual, ["Xin chào.", "Tôi là Lan."])

    def test_closing_quote_stays_with_its_sentence(self):
        actual = sent_tokenize('Cô ấy nói: "Tôi đi đây." Sau đó im lặng.')
        expected = ['Cô ấy nói: "Tôi đi đây."', "Sau đó im lặng."]
        self.assertEqual(actual, expected)

        actual = sent_tokenize("(Xem phụ lục.) Phần tiếp theo.")
        self.assertEqual(actual, ["(Xem phụ lục.)", "Phần tiếp theo."])

    def test_quoted_question_followed_by_lowercase(self):
        text = 'Anh ấy hỏi "Đi đâu?" rồi cười.'
        self.assertEqual(sent_tokenize(text), [text])
