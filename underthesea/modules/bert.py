
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer

from underthesea.modules.scalar_mix import ScalarMix


class BertTokenizer:
    r"""
    Splits a single word into the subwords of a pretrained model in `transformers`.

    PhoBERT is trained on word-segmented text in which the syllables of a word are joined by
    underscores, while words in underthesea contain spaces (``'Việt Nam'``). They are converted
    to the PhoBERT format (``'Việt_Nam'``) before tokenization.

    Only the name of the model is pickled, so that saved parsers do not depend on the internals of
    the tokenizers in a specific version of `transformers`.

    Args:
        model (str):
            Path or name of the pretrained model, e.g., ``'vinai/phobert-base'``.
    """

    def __init__(self, model):
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.join_syllables = 'phobert' in type(self.tokenizer).__name__.lower()

    def __call__(self, word):
        if self.join_syllables:
            word = '_'.join(word.split())
        return self.tokenizer.tokenize(word)

    def __getstate__(self):
        return {'model': self.model}

    def __setstate__(self, state):
        self.__init__(state['model'])


class BertEmbedding(nn.Module):
    r"""
    A module that directly utilizes the pretrained models in `transformers`_ to produce BERT representations.

    While mainly tailored to provide input preparation and post-processing for the BERT model,
    it is also compatiable with other pretrained language models like XLNet, RoBERTa and ELECTRA, etc.

    Args:
        model (str):
            Path or name of the pretrained models registered in `transformers`_, e.g., ``'bert-base-cased'``.
        n_layers (int):
            The number of layers from the model to use.
            If 0, uses all layers.
        n_out (int):
            The requested size of the embeddings.
            If 0, uses the size of the pretrained embedding model.
        pad_index (int):
            The index of the padding token in the BERT vocabulary. Default: 0.
        max_len (int):
            Sequences should not exceed the specfied max length. Default: 512.
        dropout (float):
            The dropout ratio of BERT layers. Default: 0.
            This value will be passed into the :class:`ScalarMix` layer.
        requires_grad (bool):
            If ``True``, the model parameters will be updated together with the downstream task.
            Default: ``False``.

    .. _transformers:
        https://github.com/huggingface/transformers
    """

    def __init__(self, model, n_layers, n_out, pad_index=0, max_len=512, dropout=0, requires_grad=False):
        super().__init__()

        self.model = model
        self.bert = AutoModel.from_pretrained(model)
        self.bert = self.bert.requires_grad_(requires_grad)
        self.n_layers = n_layers or self.bert.config.num_hidden_layers
        self.hidden_size = self.bert.config.hidden_size
        self.n_out = n_out or self.hidden_size
        self.pad_index = pad_index
        self.max_len = max_len
        self.dropout = dropout
        self.requires_grad = requires_grad
        # the number of subwords that the model can encode at once
        # RoBERTa-like models (e.g. PhoBERT) reserve the first two positions
        max_positions = getattr(self.bert.config, 'max_position_embeddings', None)
        self.max_subwords = max_positions - 2 if max_positions and max_positions > 2 else None

        self.scalar_mix = ScalarMix(self.n_layers, dropout)
        self.projection = nn.Linear(self.hidden_size, self.n_out, False) if self.hidden_size != n_out else nn.Identity()

    def __repr__(self):
        s = f"{self.model}, n_layers={self.n_layers}, n_out={self.n_out}, pad_index={self.pad_index}"
        if self.max_len is not None:
            s += f", max_len={self.max_len}"
        if self.dropout > 0:
            s += f", dropout={self.dropout}"
        if self.requires_grad:
            s += f", requires_grad={self.requires_grad}"

        return f"{self.__class__.__name__}({s})"

    def encode(self, subwords, mask):
        r"""
        Encodes subwords, window by window if there are more of them than the model supports.

        Args:
            subwords (~torch.Tensor): ``[batch_size, n_subwords]``.
            mask (~torch.BoolTensor): ``[batch_size, n_subwords]``.

        Returns:
            ~torch.Tensor:
                Mixed hidden states of shape ``[batch_size, n_subwords, hidden_size]``.
        """
        n_subwords = subwords.size(1)
        window = self.max_subwords or n_subwords
        outputs = []
        for start in range(0, n_subwords, window):
            window_mask = mask[:, start:start + window]
            # skip the sentences that end before this window
            rows = window_mask.any(1)
            hidden_states = self.bert(subwords[:, start:start + window][rows],
                                      attention_mask=window_mask[rows].long(),
                                      output_hidden_states=True).hidden_states
            mixed = self.scalar_mix(hidden_states[-self.n_layers:])
            output = mixed.new_zeros(*window_mask.shape, self.hidden_size)
            output[rows] = mixed
            outputs.append(output)
        return torch.cat(outputs, 1)

    def forward(self, subwords):
        r"""
        Args:
            subwords (~torch.Tensor): ``[batch_size, seq_len, fix_len]``.

        Returns:
            ~torch.Tensor:
                BERT embeddings of shape ``[batch_size, seq_len, n_out]``.
        """
        batch_size, seq_len, fix_len = subwords.shape
        if self.max_len and seq_len > self.max_len:
            raise RuntimeError(f"Token indices sequence length is longer than the specified max length "
                               f"({seq_len} > {self.max_len})")

        mask = subwords.ne(self.pad_index)
        lens = mask.sum((1, 2))
        # [batch_size, n_subwords]
        subwords = pad_sequence(subwords[mask].split(lens.tolist()), True)
        bert_mask = pad_sequence(mask[mask].split(lens.tolist()), True)
        # [batch_size, n_subwords, hidden_size]
        bert = self.encode(subwords, bert_mask)
        # [batch_size, n_subwords]
        bert_lens = mask.sum(-1)
        bert_lens = bert_lens.masked_fill_(bert_lens.eq(0), 1)
        # [batch_size, seq_len, fix_len, hidden_size]
        embed = bert.new_zeros(*mask.shape, self.hidden_size)
        embed = embed.masked_scatter_(mask.unsqueeze(-1), bert[bert_mask])
        # [batch_size, seq_len, hidden_size]
        embed = embed.sum(2) / bert_lens.unsqueeze(-1)
        embed = self.projection(embed)

        return embed
