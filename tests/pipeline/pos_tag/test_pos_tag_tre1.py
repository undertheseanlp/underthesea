# -*- coding: utf-8 -*-
from unittest import TestCase

from underthesea import pos_tag
from underthesea.pipeline.pos_tag.model_tre1 import word2features


class TestPostagTre1(TestCase):
    def test_empty(self):
        self.assertEqual(pos_tag("", model="tre-1"), [])

    def test_universal_tags(self):
        expected = [("Tôi", "PRON"), ("yêu", "VERB"), ("Việt Nam", "PROPN")]
        self.assertEqual(pos_tag("Tôi yêu Việt Nam", model="tre-1"), expected)
        # the model is cached: repeated calls give the same output
        self.assertEqual(pos_tag("Tôi yêu Việt Nam", model="tre-1"), expected)

    def test_default_model_is_unchanged(self):
        pos_tag("Tôi yêu Việt Nam", model="tre-1")
        self.assertEqual(
            pos_tag("Tôi yêu Việt Nam"),
            [("Tôi", "P"), ("yêu", "V"), ("Việt Nam", "Np")],
        )

    def test_features_match_training(self):
        features = word2features(["Tôi", "yêu", "Việt Nam"], 2)
        self.assertEqual(len(features), 27)
        for feature in [
            "T[0]=Việt Nam",
            "T[0].istitle=True",
            "T[0].isalpha=False",
            "T[0].prefix3=Việ",
            "T[0].suffix2=am",
            "T[-1,0]=yêu|Việt Nam",
            "T[0,1]=Việt Nam|__EOS__",
            "T[1].istitle=__EOS__",
            "T[-2].lower=tôi",
            "T[0].is_in_dict=False",
        ]:
            self.assertIn(feature, features)
