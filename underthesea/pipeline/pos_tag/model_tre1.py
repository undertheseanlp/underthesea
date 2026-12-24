"""Tre-1: CRF POS tagger with Universal POS tags (UPOS), trained on UDD-1.

Model: https://huggingface.co/undertheseanlp/tre-1
(models/pos_tagger/20260131_000000/model.crfsuite)
"""
from os.path import dirname, join

MODEL_PATH = join(dirname(__file__), "models", "tre_1_20260131", "models.bin")

BOS = "__BOS__"
EOS = "__EOS__"


def word2features(tokens, i):
    """Extract the features of the i-th token.

    These must stay identical to the ones used to train Tre-1. They differ from
    the features of `underthesea_core.CRFFeaturizer` (boundary markers, bigram
    separator, prefixes and suffixes), so that featurizer can't be used here.
    """
    n = len(tokens)
    word = tokens[i]
    prev2 = tokens[i - 2] if i >= 2 else BOS
    prev1 = tokens[i - 1] if i >= 1 else BOS
    next1 = tokens[i + 1] if i + 1 < n else EOS
    next2 = tokens[i + 2] if i + 2 < n else EOS

    features = [
        f"T[0]={word}",
        f"T[0].lower={word.lower()}",
        f"T[0].istitle={word.istitle()}",
        f"T[0].isupper={word.isupper()}",
        f"T[0].isdigit={word.isdigit()}",
        f"T[0].isalpha={word.isalpha()}",
        f"T[0].prefix2={word[:2]}",
        f"T[0].prefix3={word[:3]}",
        f"T[0].suffix2={word[-2:]}",
        f"T[0].suffix3={word[-3:]}",
        f"T[-1,0]={prev1}|{word}",
        f"T[0,1]={word}|{next1}",
        # Tre-1 was trained without a dictionary: these features are always False
        "T[0].is_in_dict=False",
        "T[-1,0].is_in_dict=False",
        "T[0,1].is_in_dict=False",
    ]
    for offset, token in ((-1, prev1), (1, next1)):
        is_boundary = token in (BOS, EOS)
        features += [
            f"T[{offset}]={token}",
            f"T[{offset}].lower={token if is_boundary else token.lower()}",
            f"T[{offset}].istitle={token if is_boundary else token.istitle()}",
            f"T[{offset}].isupper={token if is_boundary else token.isupper()}",
        ]
    for offset, token in ((-2, prev2), (2, next2)):
        is_boundary = token in (BOS, EOS)
        features += [
            f"T[{offset}]={token}",
            f"T[{offset}].lower={token if is_boundary else token.lower()}",
        ]
    return features


class Tre1POSTagger:
    def __init__(self, model_path=MODEL_PATH):
        # Lazy import to avoid loading underthesea_core at module load time
        from underthesea_core import CRFTagger

        self.estimator = CRFTagger()
        self.estimator.load(model_path)

    def predict(self, tokens):
        if not tokens:
            return []
        features = [word2features(tokens, i) for i in range(len(tokens))]
        return list(zip(tokens, self.estimator.tag(features)))
