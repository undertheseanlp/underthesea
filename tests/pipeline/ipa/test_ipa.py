# -*- coding: utf-8 -*-
from os.path import dirname, join
from unittest import TestCase
from underthesea.pipeline.ipa import viet2ipa


class TestIPA(TestCase):
    def test_1(self):
        actual = viet2ipa("trồng")
        expected = "tɕoŋ³²"
        self.assertEqual(expected, actual)

    def test_2(self):
        text = "chật"
        actual = viet2ipa(text)
        expected = "tɕət²¹ˀ"
        self.assertEqual(expected, actual)

    def test_3(self):
        text = 'hai âm tiết'
        actual = viet2ipa(text)
        expected = ""
        self.assertEqual(expected, actual)

    def test_4(self):
        cw = dirname(__file__)
        with open(join(cw, 'tests.txt')) as f:
            lines = f.readlines()
        items = [line.strip() for line in lines]
        for item in items:
            syllable, ipa = item.split(",")
            actual = viet2ipa(syllable)
            self.assertEqual(ipa, actual)

    def test_glide_before_ay(self):
        self.assertEqual("sʷaj³³", viet2ipa("xoay"))
        self.assertEqual("ŋʷaj²⁴", viet2ipa("ngoáy"))
        self.assertEqual("xʷəj²⁴", viet2ipa("khuấy"))
        self.assertEqual("kʷaj³³", viet2ipa("quay"))

    def test_g_and_gh_before_i(self):
        self.assertEqual("zi³²", viet2ipa("gì"))
        self.assertEqual("ɣi³³", viet2ipa("ghi"))
        self.assertEqual("ɣim³³", viet2ipa("ghim"))

    def test_uppercase(self):
        self.assertEqual("viət²¹ˀ", viet2ipa("Việt"))

    def test_ipa_tones(self):
        actual = [viet2ipa(text, tone="ipa") for text in ("ma", "mà", "má", "mả", "mã", "mạ")]
        expected = ["ma˧˧", "ma˧˨", "ma˨˦", "ma˧˩˨", "ma˧ˀ˥", "ma˨˩ˀ"]
        self.assertEqual(expected, actual)
        self.assertEqual("maːt˦˥", viet2ipa("mát", eight=True, tone="ipa"))
