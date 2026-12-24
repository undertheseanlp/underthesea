"""Calling underthesea from several threads or processes (GH-98)"""
import multiprocessing
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import underthesea.address.converter as converter
import underthesea.file_utils as file_utils
from underthesea import chunk, convert_address, ner, pos_tag, word_tokenize
from underthesea.models.fast_crf_sequence_tagger import FastCRFSequenceTagger
from underthesea.util.model_lock import model_lock
from underthesea.util.singleton import Singleton

NUM_THREADS = 8
TEXT = "Ông Putin ca ngợi những thành tựu vĩ đại của Liên Xô"


def run_in_threads(function):
    """Call function at the same time in all the threads"""
    barrier = threading.Barrier(NUM_THREADS)

    def call(_):
        barrier.wait()
        return function()

    with ThreadPoolExecutor(NUM_THREADS) as executor:
        return list(executor.map(call, range(NUM_THREADS)))


def slow_load(calls):
    load = FastCRFSequenceTagger.load

    def wrapper(self, base_path):
        calls.append(base_path)
        time.sleep(0.1)
        load(self, base_path)

    return mock.patch.object(FastCRFSequenceTagger, "load", wrapper)


class TestThreads(unittest.TestCase):
    def check_first_call(self, function, module_globals, name):
        expected = function()
        calls = []
        with mock.patch.dict(module_globals, {name: None}), slow_load(calls):
            results = run_in_threads(function)
        self.assertEqual([expected] * NUM_THREADS, results)
        self.assertEqual(1, len(calls))

    def test_word_tokenize_first_call(self):
        self.check_first_call(
            lambda: word_tokenize(TEXT), word_tokenize.__globals__, "word_tokenize_model")

    def test_pos_tag_v2_first_call(self):
        self.check_first_call(
            lambda: pos_tag(TEXT, model="v2.0"), pos_tag.__globals__, "pos_model_v2")

    def test_convert_address_first_call(self):
        address = "Phường Phúc Xá, Quận Ba Đình, Thành phố Hà Nội"
        expected = convert_address(address)
        build_index = converter._build_index

        calls = []

        def slow_build_index(data):
            calls.append(data)
            time.sleep(0.1)
            return build_index(data)

        with mock.patch.multiple(
                converter, _mapping_data=None, _index=None, _build_index=slow_build_index):
            results = run_in_threads(lambda: convert_address(address))
        self.assertEqual([expected] * NUM_THREADS, results)
        self.assertEqual(1, len(calls))

    def test_singleton_created_once(self):
        created = []

        @Singleton
        class Model:
            def __init__(self):
                created.append(self)
                time.sleep(0.05)

        instances = run_in_threads(Model.Instance)
        self.assertEqual(1, len(created))
        self.assertTrue(all(instance is created[0] for instance in instances))

    def test_predictions(self):
        texts = [f"{TEXT} năm {i}" for i in range(50)]
        for function in (word_tokenize, pos_tag, chunk, ner):
            with self.subTest(function=function.__name__):
                expected = [function(text) for text in texts]
                with ThreadPoolExecutor(NUM_THREADS) as executor:
                    self.assertEqual(expected, list(executor.map(function, texts)))


class TestProcesses(unittest.TestCase):
    def test_pool(self):
        texts = [f"{TEXT} năm {i}" for i in range(20)]
        expected = [word_tokenize(text) for text in texts]
        for method in multiprocessing.get_all_start_methods():
            with self.subTest(method=method):
                with multiprocessing.get_context(method).Pool(2) as pool:
                    result = pool.map_async(word_tokenize, texts)
                    self.assertEqual(expected, result.get(timeout=60))

    @unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "requires fork")
    def test_fork_while_loading_a_model(self):
        locked, release = threading.Event(), threading.Event()

        def hold_lock():
            with model_lock():
                locked.set()
                release.wait()

        thread = threading.Thread(target=hold_lock)
        thread.start()
        locked.wait()
        try:
            with mock.patch.dict(word_tokenize.__globals__, {"word_tokenize_model": None}):
                process = multiprocessing.get_context("fork").Process(
                    target=word_tokenize, args=(TEXT,))
                process.start()
                process.join(30)
                exitcode = process.exitcode
                process.kill()
        finally:
            release.set()
            thread.join()
        self.assertEqual(0, exitcode)


class TestDownload(unittest.TestCase):
    CONTENT = [b"a" * 1024, b"b" * 1024]

    def download(self, cache_dir, chunks):
        response = mock.Mock(status_code=200, headers={})
        response.iter_content = lambda chunk_size: chunks()
        with mock.patch.object(file_utils.requests, "head", return_value=response), \
                mock.patch.object(file_utils.requests, "get", return_value=response):
            return file_utils.get_from_cache("https://example.com/model.bin", cache_dir)

    def test_partial_file_is_not_visible(self):
        with tempfile.TemporaryDirectory() as folder:
            cache_dir = Path(folder)
            visible = []

            def chunks():
                for data in self.CONTENT:
                    yield data
                    visible.append((cache_dir / "model.bin").exists())

            path = self.download(cache_dir, chunks)
            self.assertEqual([False, False], visible)
            self.assertEqual(b"".join(self.CONTENT), path.read_bytes())
            self.assertEqual([path], list(cache_dir.iterdir()))

    def test_interrupted_download_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            def chunks():
                yield self.CONTENT[0]
                raise ConnectionError

            with self.assertRaises(ConnectionError):
                self.download(Path(folder), chunks)
            self.assertEqual([], list(Path(folder).iterdir()))


if __name__ == "__main__":
    unittest.main()
