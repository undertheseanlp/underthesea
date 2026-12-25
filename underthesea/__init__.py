"""
Underthesea
"""
# -*- coding: utf-8 -*-
import importlib
import sys
import types
from functools import cache

__author__ = """Vu Anh"""
__email__ = 'anhv.ict91@gmail.com'

# Check python version
try:
    version_info = sys.version_info
    if version_info < (3, 9, 0):
        raise RuntimeError("underthesea requires Python 3.9 or later")
except Exception:
    pass

###########################################################
# TOP-LEVEL MODULES
###########################################################
# Attributes are imported when they are first used, see `__getattr__` below
TYPE_CHECKING = False
if TYPE_CHECKING:
    from .address import convert_address
    from .agent import agent
    from .pipeline.chunking import chunk
    from .pipeline.classification import classify
    from .pipeline.dependency_parse import dependency_parse
    from .pipeline.lang_detect import lang_detect
    from .pipeline.ner import ner
    from .pipeline.pos_tag import pos_tag
    from .pipeline.restore_diacritics import restore_diacritics
    from .pipeline.sent_tokenize import sent_tokenize
    from .pipeline.sentiment import sentiment  # noqa: F401
    from .pipeline.text_normalize import text_normalize
    from .pipeline.translate import translate
    from .pipeline.word_tokenize import word_tokenize
    from .version import __version__  # noqa: F401

required_imports = {
    '__version__': 'underthesea.version',
    'chunk': 'underthesea.pipeline.chunking',
    'ner': 'underthesea.pipeline.ner',
    'pos_tag': 'underthesea.pipeline.pos_tag',
    'restore_diacritics': 'underthesea.pipeline.restore_diacritics',
    'sent_tokenize': 'underthesea.pipeline.sent_tokenize',
    'text_normalize': 'underthesea.pipeline.text_normalize',
    'word_tokenize': 'underthesea.pipeline.word_tokenize',
}

# None when the dependencies of the module are not installed
optional_imports = {
    'classify': 'underthesea.pipeline.classification',
    'sentiment': 'underthesea.pipeline.sentiment',
    'lang_detect': 'underthesea.pipeline.lang_detect',
    'dependency_parse': 'underthesea.pipeline.dependency_parse',
    'translate': 'underthesea.pipeline.translate',
    'agent': 'underthesea.agent',
    'convert_address': 'underthesea.address',
}

# Subpackages which `import underthesea` alone makes available, e.g. `underthesea.pipeline.ner`
_submodules = {
    'address', 'corpus', 'feature_engineering', 'file_utils', 'model_fetcher',
    'pipeline', 'util', 'utils', 'version',
}


@cache
def get_optional_import(module_name, object_name):
    try:
        module = __import__(module_name, fromlist=[object_name])
        return getattr(module, object_name)
    except ImportError:
        return None


def __getattr__(name):
    if name in required_imports:
        value = getattr(importlib.import_module(required_imports[name]), name)
    elif name in optional_imports:
        value = get_optional_import(optional_imports[name], name)
    elif name in _submodules:
        # Import everything, so that nested modules are available too
        for item in (*required_imports, *optional_imports):
            getattr(sys.modules[__name__], item)
        value = importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *required_imports, *optional_imports, *_submodules})


class _Module(types.ModuleType):
    def __setattr__(self, name, value):
        # `underthesea.agent` is the agent object. Importing the subpackage of the same name
        # must not replace it with the subpackage.
        if name == 'agent' and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Module

__all__ = [
    'sent_tokenize',
    'text_normalize',
    'restore_diacritics',
    'word_tokenize',
    'pos_tag',
    'chunk',
    'ner',
    'lang_detect',
    'classify',
    # 'sentiment',
    'dependency_parse',
    'translate',
    'agent',
    'convert_address',
]
