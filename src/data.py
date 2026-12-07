"""
Data loading for the from-scratch models (LSTM and Transformer).

- Encodes sentences with our shared SentencePiece model.
- Source  = tokens + [EOS]
- Target  = [BOS] + tokens + [EOS]   -> split into decoder input (no EOS) and output (no BOS)
- Batches group sentences of similar length to reduce padding.
"""

import json
import random

import sentencepiece as spm
import torch
from torch.utils.data import Dataset

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3   # fixed in scripts/train_tokenizer.py


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class TranslationDataset(Dataset):
    def __init__(self, path, sp: spm.SentencePieceProcessor, max_src_len=256, max_tgt_len=256):
        self.rows = read_jsonl(path)
        if not self.rows:
            raise ValueError(f"{path} is empty")
        fr = sp.encode([r["fr"] for r in self.rows])
        wo = sp.encode([r["wo"] for r in self.rows])
        # Truncation is only a safety net: training data was already length-filtered.
        self.src = [x[: max_src_len - 1] + [EOS_ID] for x in fr]
        self.tgt = [[BOS_ID] + y[: max_tgt_len - 2] + [EOS_ID] for y in wo]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return i, self.src[i], self.tgt[i]


def pad(seqs, value=PAD_ID):
    out = torch.full((len(seqs), max(len(s) for s in seqs)), value, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate(batch):
    idx, src, tgt = zip(*batch)
    tgt = pad(tgt)
    return {
        "idx": torch.tensor(idx),
        "src": pad(src),
        "src_lens": torch.tensor([len(s) for s in src]),
        "tgt_in": tgt[:, :-1],    # BOS w1 ... wn        (teacher forcing input)
        "tgt_out": tgt[:, 1:],    # w1 ... wn EOS         (what we predict)
    }


class TokenBatchSampler:
    """Batches of similar-length sentences, bounded by a token budget.

    1. shuffle all indices (seeded, different each epoch)
    2. cut into chunks of `chunk` sentences and sort each chunk by length
    3. fill batches until max_tokens (= batch_size x longest sentence) or max_sentences
    4. shuffle the batch order
    """

    def __init__(self, dataset, max_tokens=6000, max_sentences=256, shuffle=True, seed=13, chunk=10000):
        self.lengths = [max(len(s), len(t)) for _, s, t in (dataset[i] for i in range(len(dataset)))]
        self.max_tokens, self.max_sentences = max_tokens, max_sentences
        self.shuffle, self.seed, self.chunk = shuffle, seed, chunk
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _batches(self):
        idx = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(idx)
        batches = []
        for start in range(0, len(idx), self.chunk):
            chunk = sorted(idx[start:start + self.chunk], key=lambda i: self.lengths[i])
            batch, longest = [], 0
            for i in chunk:
                new_longest = max(longest, self.lengths[i])
                if batch and (new_longest * (len(batch) + 1) > self.max_tokens
                              or len(batch) >= self.max_sentences):
                    batches.append(batch)
                    batch, new_longest = [], self.lengths[i]
                batch.append(i)
                longest = new_longest
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())
