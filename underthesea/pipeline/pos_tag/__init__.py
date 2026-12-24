from os.path import dirname, join

from underthesea.util.model_lock import model_lock

from .model_crf import CRFPOSTagPredictor

pos_model_v2 = None
pos_model_tre1 = None


def _load_model_v2():
    global pos_model_v2
    with model_lock():
        if pos_model_v2 is None:
            # Lazy import to avoid loading underthesea_core at module load time
            from underthesea.models.fast_crf_sequence_tagger import FastCRFSequenceTagger
            tagger = FastCRFSequenceTagger()
            tagger.load(join(dirname(__file__), "models", "pos_crf_vlsp2013_20230303"))
            # Publish the model only once loaded: other threads read it without the lock
            pos_model_v2 = tagger
    return pos_model_v2


def _load_model_tre1():
    global pos_model_tre1
    with model_lock():
        if pos_model_tre1 is None:
            from .model_tre1 import Tre1POSTagger
            pos_model_tre1 = Tre1POSTagger()
    return pos_model_tre1


def pos_tag(sentence, format=None, model=None, restore_diacritics=False):
    """
    Vietnamese POS tagging

    Parameters
    ==========

    sentence: {unicode, str}
        Raw sentence
    model: str, optional
        None (default) and "v2.0" use the VLSP tagset (N, V, A, ...),
        "tre-1" uses Universal POS tags (NOUN, VERB, ADJ, ...)
    restore_diacritics: bool
        True to restore Vietnamese diacritics before tagging, for text
        written without them (e.g. "lap trinh vien"). Defaults to False.

    Returns
    =======
    tokens: list of tuple with word, pos tag
        tagged sentence
    Examples
    --------
    >>> # -*- coding: utf-8 -*-
    >>> from underthesea import pos_tag
    >>> sentence = "Chợ thịt chó nổi tiếng ở TPHCM bị truy quét"
    >>> pos_tag(sentence)
    [('Chợ', 'N'),
    ('thịt', 'N'),
    ('chó', 'N'),
    ('nổi tiếng', 'A'),
    ('ở', 'E'),
    ('TPHCM', 'Np'),
    ('bị', 'V'),
    ('truy quét', 'V')]
    >>> pos_tag("lap trinh vien tri tue nhan tao", restore_diacritics=True)
    [('lập trình viên', 'N'), ('trí tuệ', 'N'), ('nhân tạo', 'A')]
    """
    from underthesea import word_tokenize  # import here to avoid circular import

    sentence = word_tokenize(sentence, restore_diacritics=restore_diacritics)
    if model == "v2.0":
        tagger = pos_model_v2 or _load_model_v2()
        tokens = sentence
        features = [[token] for token in sentence]
        tags = tagger.predict(features)
        # output of pos_model_v2 in in BOI format B-N, B-CH, B-V,...
        # remove prefix B-
        tags = [tag[2:] for tag in tags]
        result = list(zip(tokens, tags))
    elif model == "tre-1":
        tagger = pos_model_tre1 or _load_model_tre1()
        result = tagger.predict(sentence)
    else:
        crf_model = CRFPOSTagPredictor.Instance()
        result = crf_model.predict(sentence, format)
    return result
