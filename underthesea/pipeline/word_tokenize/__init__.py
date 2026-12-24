from os.path import dirname, join

from underthesea.util.model_lock import model_lock

from .regex_tokenize import tokenize

word_tokenize_model = None

# Two-syllable words that the training corpus annotates as two separate words,
# so that the model splits them even though they are in its dictionary (#397)
COMPOUND_WORDS = {
    ("chàng", "trai"),
}


def _load_model():
    global word_tokenize_model
    with model_lock():
        if word_tokenize_model is None:
            # Lazy import to avoid loading underthesea_core at module load time
            from underthesea.models.fast_crf_sequence_tagger import FastCRFSequenceTagger
            model = FastCRFSequenceTagger()
            model.load(join(dirname(__file__), "models", "ws_crf_vlsp2013_20230727"))
            # Publish the model only once loaded: other threads read it without the lock
            word_tokenize_model = model
    return word_tokenize_model


def _join_compound_words(tokens, tags):
    """Correct the tags of COMPOUND_WORDS which the model split"""
    tags = list(tags)
    for i in range(1, len(tokens)):
        if tags[i - 1] == "I-W" or tags[i] == "I-W":
            continue
        if (tokens[i - 1].lower(), tokens[i].lower()) in COMPOUND_WORDS:
            tags[i] = "I-W"
            # "chàng | trai trẻ" becomes "chàng trai | trẻ", not "chàng trai trẻ"
            if i + 1 < len(tags) and tags[i + 1] == "I-W":
                tags[i + 1] = "B-W"
    return tags


def word_tokenize(sentence, format=None, use_token_normalize=True, fixed_words=None,
                  restore_diacritics=False):
    """
    Vietnamese word segmentation

    Args:
        sentence (str): raw sentence
        format (str, optional): format option.
            Defaults to None.
            use format=`text` for text format
        use_token_normalize (bool): True if use token_normalize
        fixed_words (list): list of fixed words
        restore_diacritics (bool): True to restore Vietnamese diacritics
            before segmentation, for text written without them
            (e.g. "lap trinh vien"). Defaults to False.

    Returns:
        :obj:`list` of :obj:`str`:
            word tokens

    Examples:

        >>> # -*- coding: utf-8 -*-
        >>> from underthesea import word_tokenize
        >>> sentence = "Bác sĩ bây giờ có thể thản nhiên báo tin bệnh nhân bị ung thư"

        >>> word_tokenize(sentence)
        ["Bác sĩ", "bây giờ", "có thể", "thản nhiên", "báo tin", "bệnh nhân", "bị", "ung thư"]

        >>> word_tokenize(sentence, format="text")
        "Bác_sĩ bây_giờ có_thể thản_nhiên báo_tin bệnh_nhân bị ung_thư"

        >>> word_tokenize("lap trinh vien tri tue nhan tao", restore_diacritics=True)
        ["lập trình viên", "trí tuệ", "nhân tạo"]
    """
    if fixed_words is None:
        fixed_words = []
    if restore_diacritics:
        # Lazy import: the diacritics model is only loaded when requested
        from underthesea.pipeline.restore_diacritics import restore_diacritics as _restore
        sentence = _restore(sentence)
    tokens = tokenize(sentence, use_token_normalize=use_token_normalize, fixed_words=fixed_words)
    features = [[token] for token in tokens]
    model = word_tokenize_model or _load_model()
    tags = _join_compound_words(tokens, model.predict(features))

    output = []
    num_words = 0
    for tag, token in zip(tags, tokens):
        if tag == "I-W" and num_words > 0:
            output[-1] = output[-1] + " " + token
        else:
            output.append(token)
        num_words += 1
    if format == "text":
        output = " ".join([item.replace(" ", "_") for item in output])
    return output
