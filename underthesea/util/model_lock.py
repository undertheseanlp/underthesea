"""Lock guarding the lazy loading of the models shared by all threads."""
import os
import threading

_lock = threading.RLock()


def model_lock():
    """Return the lock to hold while loading a model.

    One reentrant lock is shared by all the models, so loaders can be nested
    (e.g. ``ner`` -> ``chunk`` -> ``pos_tag``) without lock ordering issues.
    It is only needed until a model is loaded, not to run predictions.
    """
    return _lock


def _reset_lock():
    global _lock
    _lock = threading.RLock()


# If a process is forked while another thread is loading a model, the child
# inherits a lock that nobody will ever release.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lock)
