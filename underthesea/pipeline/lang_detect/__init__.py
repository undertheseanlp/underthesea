import os

from underthesea_core import FastText

from underthesea.model_fetcher import ModelFetcher
from underthesea.util.model_lock import model_lock

lang_detect_model = None


def _load_model():
    global lang_detect_model
    with model_lock():
        if lang_detect_model is None:
            model_name = "LANG_DETECT_FAST_TEXT"
            model_path = ModelFetcher.get_model_path(model_name)
            if not os.path.exists(model_path):
                ModelFetcher.download(model_name)
            lang_detect_model = FastText.load(str(model_path))
    return lang_detect_model


def lang_detect(text):
    model = lang_detect_model or _load_model()
    predictions = model.predict(text, k=1)
    language = predictions[0][0]
    return language
