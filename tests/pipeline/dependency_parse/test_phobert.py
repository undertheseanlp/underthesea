"""Tests for the dependency parser with PhoBERT features (GH-376).

A tiny, randomly initialized PhoBERT is created locally, so nothing is downloaded.
"""

import os
import pickle
import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import PhobertTokenizer, RobertaConfig, RobertaModel

from underthesea import dependency_parse
from underthesea.models.dependency_parser import DependencyParser
from underthesea.modules.bert import BertEmbedding, BertTokenizer
from underthesea.modules.embeddings import FieldEmbeddings
from underthesea.trainers import ParserTrainer
from underthesea.trainers.dependency_parser_trainer import DependencyParserTrainer

SENTENCES = [
    [("Tôi", 2, "nsubj"), ("yêu", 0, "root"), ("Việt Nam", 2, "obj")],
    [("Sinh viên", 2, "nsubj"), ("đọc", 0, "root"), ("sách", 2, "obj"), ("lắm", 2, "advmod")],
]
VOCAB = ["Tôi", "yêu", "Việt_Nam", "Sinh_viên", "đọc", "s@@", "á@@", "c@@", "h", "lắm"]


def create_phobert(folder):
    vocab_file = os.path.join(folder, "vocab.txt")
    merges_file = os.path.join(folder, "bpe.codes")
    with open(vocab_file, "w", encoding="utf-8") as f:
        f.writelines(f"{token} 1\n" for token in VOCAB)
    # merges that build every whole word of the vocabulary
    merges = []
    for token in VOCAB:
        if token.endswith("@@") or len(token) == 1:
            continue
        for i in range(1, len(token)):
            end = "</w>" if i == len(token) - 1 else ""
            merges.append(f"{token[:i]} {token[i]}{end} 1\n")
    with open(merges_file, "w", encoding="utf-8") as f:
        f.writelines(merges)
    tokenizer = PhobertTokenizer(vocab_file, merges_file)
    tokenizer.save_pretrained(folder)
    config = RobertaConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=18, type_vocab_size=1,
        pad_token_id=1, bos_token_id=0, eos_token_id=2)
    RobertaModel(config).save_pretrained(folder)


class TestPhoBertDependencyParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp_dir.cleanup)
        cls.phobert = os.path.join(temp_dir.name, "phobert")
        os.makedirs(cls.phobert)
        create_phobert(cls.phobert)

        data = os.path.join(temp_dir.name, "data.txt")
        with open(data, "w", encoding="utf-8") as f:
            for sentence in SENTENCES * 4:
                for i, (word, head, rel) in enumerate(sentence, 1):
                    f.write(f"{i}\t{word}\t{word}\t_\t_\t_\t{head}\t{rel}\t_\t_\n")
                f.write("\n")
        cls.corpus = SimpleNamespace(train=data, dev=data, test=data)

        torch.manual_seed(0)
        cls.model_path = os.path.join(temp_dir.name, "parser")
        ParserTrainer(cls.corpus, feat="bert", bert=cls.phobert).train(
            cls.model_path, max_epochs=20, buckets=2)
        cls.parser = DependencyParser.load(cls.model_path)

    def test_tokenizer(self):
        tokenize = BertTokenizer(self.phobert)
        for tokenizer in (tokenize, pickle.loads(pickle.dumps(tokenize))):
            self.assertEqual(tokenizer("Việt Nam"), ["Việt_Nam"])
            self.assertEqual(tokenizer("sách"), ["s@@", "á@@", "c@@", "h"])

    def test_subword_ids(self):
        field = self.parser.FEAT
        vocab = field.vocab
        ids = field.transform([["Tôi", "Việt Nam", "sách", "xyz"]])[0].tolist()
        self.assertEqual(ids[0][0], vocab["<s>"])
        self.assertEqual(ids[1][0], vocab["Tôi"])
        self.assertEqual(ids[2][0], vocab["Việt_Nam"])
        self.assertEqual(ids[3], [vocab[i] for i in ("s@@", "á@@", "c@@", "h")])
        self.assertIn(vocab["<unk>"], ids[4])

    def test_load(self):
        self.assertEqual(self.parser.feat, "bert")
        self.assertIsInstance(self.parser.feat_embed, BertEmbedding)
        state = torch.load(self.model_path, map_location="cpu", weights_only=False)["state_dict"]
        loaded = self.parser.state_dict()
        self.assertEqual(set(state), set(loaded))
        for name, weight in state.items():
            self.assertTrue(torch.equal(weight, loaded[name].cpu()), name)

    def test_predict_learned_trees(self):
        words = [[word for word, _, _ in sentence] for sentence in SENTENCES]
        dataset = self.parser.predict(words)
        actual = [list(zip(s.values[1], s.values[6], s.values[7])) for s in dataset.sentences]
        self.assertEqual(actual, SENTENCES)

    def test_predict_long_sentence(self):
        # more subwords than the 16 that the model can encode at once
        dataset = self.parser.predict([["sách"] * 30, ["Tôi", "yêu"]])
        self.assertEqual([len(s.values[6]) for s in dataset.sentences], [30, 2])

    def test_windows_do_not_change_short_sentences(self):
        embed = self.parser.feat_embed
        long, short = self.parser.FEAT.transform([["sách"] * 30, ["Tôi", "yêu", "sách"]])
        batch = self.parser.FEAT.compose([long, short])
        with torch.no_grad():
            together = embed(batch)
            alone = embed(self.parser.FEAT.compose([short]))
        self.assertFalse(together.isnan().any())
        torch.testing.assert_close(together[1, :len(short)], alone[0], atol=1e-5, rtol=1e-4)

    def test_pipeline(self):
        actual = dependency_parse("Tôi yêu Việt Nam", model=self.model_path)
        self.assertEqual(actual, SENTENCES[0])

    def test_trainer_keeps_hyperparameters(self):
        parser = DependencyParser(
            embeddings=[FieldEmbeddings()], init_pre_train=True, feat="bert", bert=self.phobert,
            n_feat_embed=0, n_bert_layers=2, n_lstm_hidden=20)
        path = self.model_path + "-small"
        DependencyParserTrainer(parser, self.corpus).train(path, max_epochs=1, buckets=2)
        loaded = DependencyParser.load(path)
        self.assertEqual(loaded.feat_embed.n_layers, 2)
        self.assertEqual(loaded.feat_embed.n_out, 16)
        self.assertEqual(loaded.args["n_lstm_hidden"], 20)
        self.assertEqual(len(loaded.predict([["Tôi", "yêu"]]).sentences), 1)


if __name__ == "__main__":
    unittest.main()
