#!/usr/bin/env python3
"""
French -> Wolof Neural Machine Translation: mT5-small vs LSTM vs Transformer.
CS4714 Natural Language Processing - final project - Daro Dieng SARR (DAUST).

Run:   python code.py        (installs: pip install -r requirements.txt)

It does everything reported in the report, in order:
  1. loads the GalsenAI corpus from dataset.csv; if dataset.csv is missing or only holds the dataset link, it downloads
     the corpus from Hugging Face (public, no login needed) and saves it as dataset.csv
  2. audits it
  3. downloads the external test sets (MAFAND-MT fr-wol from GitHub; FLORES: FLORES+ from Hugging Face if you are
     logged in with access, otherwise the public FLORES-200 archive) and removes every overlapping pair
  4. cleans the data and builds leakage-free splits and nested 25/50/100% training subsets
  5. trains the shared SentencePiece tokenizer and applies the length filter
  6. trains 9 LSTM and 15 Transformer runs from scratch (3 seeds) and translates the test sets (beam 5)
  7. fine-tunes mT5-small on 25/50/100% and translates with NLLB-200 zero-shot
  8. scores everything (chrF++, BLEU, repetition, per source, seed means, paired bootstrap, training cost)
  9. recomputes the human-evaluation statistics from human_eval/ (the ratings themselves were done by hand)

Full run: about one day with a GPU. It can be interrupted and restarted; finished steps are skipped.
Quick end-to-end check on a tiny subset:  WOLOF_SMOKE=1 python code.py   (use a fresh folder; numbers are meaningless)
GPU training is not bit-for-bit deterministic, so re-run scores differ slightly from the report
(typically within the seed standard deviations it reports).
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")          # one GPU (multi-GPU DataParallel runs out of memory with mT5)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import csv
import inspect
import json
import math
import random
import re
import shutil
import statistics
import tarfile
import time
import unicodedata
import urllib.request
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sacrebleu.metrics import BLEU, CHRF
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# MODEL CODE: DATA LOADING
# =============================================================================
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

# =============================================================================
# MODEL CODE: LSTM ENCODER-DECODER WITH LUONG ATTENTION
# =============================================================================
class Encoder(nn.Module):
    def __init__(self, embedding, emb_dim, hidden, layers, dropout):
        super().__init__()
        self.embedding = embedding
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                           bidirectional=True, dropout=dropout if layers > 1 else 0.0)

    def forward(self, src, src_lens):
        x = self.dropout(self.embedding(src))                               # (B, S, E)
        # Packing makes the LSTM skip padding, so the backward direction
        # starts at the real last word, not at a <pad>.
        packed = pack_padded_sequence(x, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))  # (B, S, 2He)
        return out, h, c                                                    # h, c: (2L, B, He)


class LuongAttention(nn.Module):
    """score(s_t, h_i) = s_t^T W_a h_i"""

    def __init__(self, enc_dim, dec_dim):
        super().__init__()
        self.W_a = nn.Linear(enc_dim, dec_dim, bias=False)

    def forward(self, queries, keys, values, mask):
        # queries: (B, T, Hd) decoder states; keys = W_a h: (B, S, Hd); values = h: (B, S, 2He)
        scores = torch.bmm(queries, keys.transpose(1, 2))                   # (B, T, S)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))      # padding gets 0 weight
        alpha = F.softmax(scores, dim=-1)
        context = torch.bmm(alpha, values)                                  # (B, T, 2He)
        return context, alpha


class Decoder(nn.Module):
    def __init__(self, embedding, emb_dim, enc_dim, hidden, layers, dropout, vocab):
        super().__init__()
        self.embedding = embedding
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.attention = LuongAttention(enc_dim, hidden)
        self.W_c = nn.Linear(enc_dim + hidden, hidden)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, tgt_in, state, keys, values, mask):
        # Without input feeding, every time step can be computed in one call
        # (teacher forcing in training) or one step at a time (decoding).
        y = self.dropout(self.embedding(tgt_in))                            # (B, T, E)
        s, state = self.rnn(y, state)                                       # (B, T, Hd)
        context, alpha = self.attention(s, keys, values, mask)
        h_tilde = torch.tanh(self.W_c(torch.cat([context, s], dim=-1)))     # attentional state
        logits = self.out(self.dropout(h_tilde))                            # (B, T, V)
        return logits, state, alpha


class Seq2SeqLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, enc_hidden=256, layers=2, dropout=0.3):
        super().__init__()
        dec_hidden = 2 * enc_hidden
        # One embedding table shared by encoder and decoder (joint FR+WO vocabulary)
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.encoder = Encoder(self.embedding, emb_dim, enc_hidden, layers, dropout)
        self.decoder = Decoder(self.embedding, emb_dim, 2 * enc_hidden, dec_hidden, layers, dropout, vocab_size)
        # "Bridge": turn final encoder states (both directions) into the decoder's initial state
        self.bridge_h = nn.Linear(2 * enc_hidden, dec_hidden)
        self.bridge_c = nn.Linear(2 * enc_hidden, dec_hidden)
        self.layers = layers

    # -- helpers -------------------------------------------------------------
    def _bridge(self, h, lin):
        # h: (2L, B, He) ordered [l0_fwd, l0_bwd, l1_fwd, l1_bwd, ...]
        L, B = self.layers, h.size(1)
        h = h.view(L, 2, B, -1).permute(0, 2, 1, 3).reshape(L, B, -1)       # (L, B, 2He)
        return torch.tanh(lin(h)).contiguous()

    # -- training ------------------------------------------------------------
    def forward(self, src, src_lens, tgt_in):
        memory = self.encode(src, src_lens)
        logits, _, _ = self.decoder(tgt_in, (memory["h0"], memory["c0"]),
                                    memory["keys"], memory["values"], memory["mask"])
        return logits                                                       # (B, T, V)

    # -- decoding interface --------------------------------------------------
    def encode(self, src, src_lens):
        values, h, c = self.encoder(src, src_lens)
        return {
            "values": values,
            "keys": self.decoder.attention.W_a(values),                     # computed once, reused every step
            "mask": src != PAD_ID,                                          # (B, S) True = real token
            "h0": self._bridge(h, self.bridge_h),
            "c0": self._bridge(c, self.bridge_c),
        }

    def decode_step(self, ys, memory, state=None):
        if state is None:
            state = (memory["h0"], memory["c0"])
        logits, state, _ = self.decoder(ys[:, -1:], state, memory["keys"], memory["values"], memory["mask"])
        return F.log_softmax(logits[:, -1], dim=-1), state

    @staticmethod
    def repeat_memory(memory, k):
        out = {}
        for name, t in memory.items():
            dim = 1 if name in ("h0", "c0") else 0                          # LSTM states have batch on dim 1
            out[name] = t.repeat_interleave(k, dim=dim)
        return out

    @staticmethod
    def reorder_state(state, index):
        h, c = state
        return h.index_select(1, index), c.index_select(1, index)

# =============================================================================
# MODEL CODE: TRANSFORMER FROM SCRATCH
# =============================================================================
# ----------------------------------------------------------------------------- building blocks
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.d_k = n_heads, d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(attn_dropout)
        self.last_weights = None              # kept for visualisation / tests

    def _split(self, x):                       # (B, L, d) -> (B, h, L, d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        """mask: bool, broadcastable to (B, h, Lq, Lk); True = may attend."""
        q, k, v = self._split(self.W_q(query)), self._split(self.W_k(key)), self._split(self.W_v(value))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)          # (B, h, Lq, Lk)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        self.last_weights = weights.detach()
        out = self.dropout(weights) @ v                                 # (B, h, Lq, d_k)
        B, _, Lq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.h * self.d_k)   # concatenate heads
        return self.W_o(out)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                          # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # 1/10000^(2i/d)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)                                    # saved with the model, not trained

    def forward(self, x):                                                 # x: (B, L, d)
        if x.size(1) > self.pe.size(0):
            raise ValueError(f"Sequence length {x.size(1)} exceeds positional table {self.pe.size(0)}")
        return x + self.pe[: x.size(1)]


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.lin1, self.lin2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.lin2(self.dropout(F.relu(self.lin1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, attn_dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        h = self.ln1(x)                                                   # Pre-LN
        x = x + self.dropout(self.self_attn(h, h, h, src_mask))          # residual
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, attn_dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, attn_dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, enc, causal_mask, src_mask):
        h = self.ln1(y)
        y = y + self.dropout(self.self_attn(h, h, h, causal_mask))        # masked self-attention
        h = self.ln2(y)
        y = y + self.dropout(self.cross_attn(h, enc, enc, src_mask))      # look at the French sentence
        y = y + self.dropout(self.ff(self.ln3(y)))
        return y


def causal_mask(T, device):
    """(1, 1, T, T) lower-triangular: position t may attend to positions <= t."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device)).view(1, 1, T, T)


# ----------------------------------------------------------------------------- model
class TransformerNMT(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, d_ff=1024, enc_layers=6, dec_layers=6,
                 dropout=0.3, attn_dropout=0.1, max_len=1024):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        self.enc_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout, attn_dropout) for _ in range(enc_layers)])
        self.dec_layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout, attn_dropout) for _ in range(dec_layers)])
        self.enc_ln, self.dec_ln = nn.LayerNorm(d_model), nn.LayerNorm(d_model)   # final LN (Pre-LN needs it)
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embedding" not in name:
                nn.init.xavier_uniform_(p)
        # embeddings are scaled by sqrt(d) in _embed, so start them at std d^-0.5
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()

    def _embed(self, tokens):
        return self.dropout(self.pos(self.embedding(tokens) * math.sqrt(self.d_model)))

    def _project(self, y):
        return y @ self.embedding.weight.t()             # output layer tied to the embedding matrix

    def _decode(self, ys, memory):
        y = self._embed(ys)
        cm = causal_mask(ys.size(1), ys.device)
        for layer in self.dec_layers:
            y = layer(y, memory["enc"], cm, memory["src_mask"])
        return self._project(self.dec_ln(y))             # (B, T, V)

    # -- training ------------------------------------------------------------
    def forward(self, src, src_lens, tgt_in):
        return self._decode(tgt_in, self.encode(src, src_lens))

    # -- decoding interface --------------------------------------------------
    def encode(self, src, src_lens=None):
        src_mask = (src != PAD_ID).view(src.size(0), 1, 1, src.size(1))  # (B, 1, 1, S) True = real token
        x = self._embed(src)
        for layer in self.enc_layers:
            x = layer(x, src_mask)
        return {"enc": self.enc_ln(x), "src_mask": src_mask}

    def decode_step(self, ys, memory, state=None):
        # No cache: recompute the decoder over the whole prefix (simple; sentences are short)
        logits = self._decode(ys, memory)
        return F.log_softmax(logits[:, -1], dim=-1), None

    @staticmethod
    def repeat_memory(memory, k):
        return {name: t.repeat_interleave(k, dim=0) for name, t in memory.items()}

    @staticmethod
    def reorder_state(state, index):
        return state                                      # stateless: nothing to reorder

# =============================================================================
# MODEL CODE: GREEDY AND BEAM-SEARCH DECODING
# =============================================================================
def strip(ids):
    """Cut a generated sequence at the first EOS and drop BOS/PAD."""
    out = []
    for t in ids:
        if t == EOS_ID:
            break
        if t not in (BOS_ID, PAD_ID):
            out.append(t)
    return out


@torch.no_grad()
def greedy(model, src, src_lens, max_len):
    model.eval()
    memory = model.encode(src, src_lens)
    B = src.size(0)
    ys = torch.full((B, 1), BOS_ID, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    state = None
    for _ in range(max_len):
        logp, state = model.decode_step(ys, memory, state)
        nxt = logp.argmax(-1)
        nxt = nxt.masked_fill(done, PAD_ID)                  # finished sentences only get padding
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        done |= nxt == EOS_ID
        if done.all():
            break
    return [strip(row) for row in ys[:, 1:].tolist()]


@torch.no_grad()
def beam_search(model, src, src_lens, max_len, beam=5, len_penalty=1.0):
    """Batched beam search. Final score = log-prob / length**len_penalty."""
    model.eval()
    B, K = src.size(0), beam
    dev = src.device
    memory = model.repeat_memory(model.encode(src, src_lens), K)          # batch becomes B*K
    ys = torch.full((B * K, 1), BOS_ID, dtype=torch.long, device=dev)
    scores = torch.zeros(B, K, device=dev)
    scores[:, 1:] = float("-inf")                                         # start with one live beam
    finished = torch.zeros(B * K, dtype=torch.bool, device=dev)
    state = None
    for _ in range(max_len):
        logp, state = model.decode_step(ys, memory, state)                # (B*K, V)
        V = logp.size(-1)
        # A finished hypothesis can only be extended by EOS, at no cost: its score is frozen.
        frozen = torch.full_like(logp, float("-inf"))
        frozen[:, EOS_ID] = 0.0
        logp = torch.where(finished.unsqueeze(1), frozen, logp)
        cand = (scores.view(-1, 1) + logp).view(B, K * V)
        scores, flat_idx = cand.topk(K, dim=-1)                           # (B, K)
        beam_idx, tok = flat_idx // V, flat_idx % V
        rows = (torch.arange(B, device=dev).unsqueeze(1) * K + beam_idx).view(-1)
        ys = torch.cat([ys[rows], tok.view(-1, 1)], dim=1)
        finished = finished[rows] | (tok.view(-1) == EOS_ID)
        state = model.reorder_state(state, rows)
        if finished.all():
            break
    # Length-normalise and pick the best hypothesis per sentence
    seqs = [strip(row) for row in ys[:, 1:].tolist()]
    lengths = torch.tensor([len(s) + 1 for s in seqs], device=dev, dtype=torch.float).view(B, K)
    best = (scores / lengths.pow(len_penalty)).argmax(-1)
    return [seqs[b * K + best[b].item()] for b in range(B)]


def translate(model, loader, device, max_len_fn, method="greedy", beam=5):
    """Translate a whole DataLoader; returns hypotheses in the dataset's original order."""
    hyps = {}
    for batch in loader:
        src, lens = batch["src"].to(device), batch["src_lens"].to(device)
        max_len = max_len_fn(int(lens.max()))
        if method == "greedy":
            out = greedy(model, src, lens, max_len)
        else:
            out = beam_search(model, src, lens, max_len, beam=beam)
        for i, ids in zip(batch["idx"].tolist(), out):
            hyps[i] = ids
    return [hyps[i] for i in range(len(hyps))]

# =============================================================================
# 0. SETTINGS
# =============================================================================
SMOKE = os.environ.get("WOLOF_SMOKE") == "1"          # quick end-to-end check on a tiny subset
SEED = 13                                             # data splits and subsets
TRAIN_SEEDS = [13] if SMOKE else [13, 21, 42]         # model training seeds
DATASET_ID = "galsenai/centralized_wolof_french_translation_data"
MT5_NAME = os.environ.get("WOLOF_MT5_MODEL", "google/mt5-small")
NLLB_NAME = os.environ.get("WOLOF_NLLB_MODEL", "facebook/nllb-200-distilled-600M")
SKIP_NLLB = os.environ.get("WOLOF_SKIP_NLLB") == "1"
MAFAND_URL = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/fr-wol/{split}.json"
FLORES_TAR_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
B, G, U = "bilalfaye/english-wolof-french-translation", "galsenai/french-wolof-translation", "UNKNOWN"
TEST_SIZE = {B: 2000, G: 1000, U: 300}
if SMOKE:
    TEST_SIZE = {B: 40, G: 20, U: 6}
DEV_SIZE = {k: v // 2 for k, v in TEST_SIZE.items()}
FRACTIONS = (0.25, 0.50, 1.00)
EVAL_SETS = ["test", "mafand_test", "flores_devtest"]

D_RAW, D_PROC, D_FINAL, D_EXT = Path("data/raw"), Path("data/processed"), Path("data/final"), Path("data/external")
D_ART, D_EXP, D_RES, D_REP = Path("artifacts"), Path("experiments"), Path("results"), Path("reports")

LSTM_CFG = {
    "model": {"name": "lstm", "emb_dim": 256, "enc_hidden": 256, "layers": 2, "dropout": 0.3},
    "train": {"max_epochs": 60, "lr": 1e-3, "scheduler": "plateau", "warmup_steps": 0, "label_smoothing": 0.1,
              "clip_grad": 1.0, "patience": 3, "log_every": 100, "max_hours": 10},
}
TRANSFORMER_CFG = {
    "model": {"name": "transformer", "d_model": 256, "n_heads": 4, "d_ff": 1024, "enc_layers": 6, "dec_layers": 6,
              "dropout": 0.3, "attn_dropout": 0.1},
    "train": {"max_epochs": 60, "lr": 5e-4, "scheduler": "inverse_sqrt", "warmup_steps": 1000, "betas": [0.9, 0.98],
              "eps": 1e-9, "label_smoothing": 0.1, "clip_grad": 1.0, "patience": 3, "log_every": 100, "max_hours": 10},
}
DATA_CFG = {"max_tokens": 6000, "max_sentences": 256}
EVAL_CFG = {"max_len_a": 1.5, "max_len_b": 10}
if SMOKE:
    for cfg in (LSTM_CFG, TRANSFORMER_CFG):
        cfg["train"].update(max_epochs=2, warmup_steps=min(cfg["train"]["warmup_steps"], 20), log_every=20)


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def norm(text):
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip().lower()


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_lines(path):
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# 1. DATA: load, audit
# =============================================================================
def load_corpus():
    p = Path("dataset.csv")
    if p.exists():
        df = pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")
        if {"wo", "fr", "source"} <= set(df.columns):
            print(f"Loaded {len(df)} rows from dataset.csv")
            return df[["wo", "fr", "source"]].reset_index(drop=True)
        print("dataset.csv does not contain the corpus columns; downloading from Hugging Face instead.")
    from datasets import load_dataset
    ds = load_dataset(DATASET_ID)
    df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)[["wo", "fr", "source"]]
    df.to_csv(p, index=False, encoding="utf-8")
    print(f"Downloaded {len(df)} rows from {DATASET_ID} and saved them to dataset.csv")
    return df


def audit(df):
    banner("1. DATA AUDIT")
    src = df["source"].fillna(U)
    valid = df.dropna(subset=["wo", "fr"])
    valid = valid[valid["wo"].str.strip().ne("") & valid["fr"].str.strip().ne("")]
    wo_n, fr_n = valid["wo"].map(norm), valid["fr"].map(norm)
    rep = {
        "n_rows": len(df),
        "rows_per_source": src.value_counts().to_dict(),
        "wo_null_or_blank": int(len(df) - len(valid)),
        "normalized_duplicate_pairs": int(pd.DataFrame({"w": wo_n, "f": fr_n}).duplicated().sum()),
        "fr_with_multiple_wo": int((pd.DataFrame({"w": wo_n, "f": fr_n}).groupby("f")["w"].nunique() > 1).sum()),
        "median_wolof_words_per_source": valid.assign(s=src).groupby("s")["wo"].apply(
            lambda x: float(x.str.split().str.len().median())).to_dict(),
    }
    D_REP.mkdir(exist_ok=True)
    (D_REP / "audit.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


# =============================================================================
# 2. EXTERNAL TEST SETS (MAFAND-MT fr-wol, FLORES-200 fra/wol)
# =============================================================================
def _read_any_json(text):
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _mafand(split):
    raw = urllib.request.urlopen(MAFAND_URL.format(split=split), timeout=120).read().decode("utf-8")
    rows = [r.get("translation", r) for r in _read_any_json(raw)]
    return [{"fr": r["fr"], "wo": r["wol"]} for r in rows]


def _flores():
    """Returns {"dev": pairs, "devtest": pairs}. FLORES+ (Hugging Face, gated) if logged in, else public FLORES-200."""
    try:
        from huggingface_hub import get_token, hf_hub_download
        if get_token():
            out = {}
            for split in ("dev", "devtest"):
                side = {}
                for lang in ("fra_Latn", "wol_Latn"):
                    path = hf_hub_download("openlanguagedata/flores_plus", f"{split}/{lang}.jsonl", repo_type="dataset")
                    side[lang] = {r["id"]: r["text"] for r in _read_any_json(Path(path).read_text(encoding="utf-8"))}
                out[split] = [{"fr": side["fra_Latn"][i], "wo": side["wol_Latn"][i]}
                              for i in side["fra_Latn"] if i in side["wol_Latn"]]
            print("FLORES: using FLORES+ from Hugging Face (openlanguagedata/flores_plus)")
            return out, "FLORES+ (openlanguagedata/flores_plus)"
    except Exception as e:
        print(f"FLORES+ not available ({type(e).__name__}); using the public FLORES-200 archive.")
    tar_path = D_RAW / "flores200_dataset.tar.gz"
    if not tar_path.exists():
        print(f"Downloading {FLORES_TAR_URL} ...")
        urllib.request.urlretrieve(FLORES_TAR_URL, tar_path)
    out = {}
    with tarfile.open(tar_path, "r:gz") as tar:
        for split in ("dev", "devtest"):
            get = lambda lang: tar.extractfile(f"flores200_dataset/{split}/{lang}.{split}").read().decode("utf-8").splitlines()
            fr, wo = get("fra_Latn"), get("wol_Latn")
            assert len(fr) == len(wo), "FLORES sides differ in length"
            out[split] = [{"fr": a, "wo": b} for a, b in zip(fr, wo)]
    return out, "FLORES-200 (dl.fbaipublicfiles.com)"


def fetch_external():
    banner("2. EXTERNAL TEST SETS")
    D_EXT.mkdir(parents=True, exist_ok=True)
    fam = D_EXT / "family"
    fam.mkdir(exist_ok=True)
    have = all((D_EXT / f"{n}.jsonl").exists() for n in ("mafand_test", "flores_devtest")) and \
        all((fam / f"{n}.jsonl").exists() for n in ("mafand_train", "mafand_dev", "flores_dev"))
    if not have:
        sets = {f"mafand_{s}": _mafand(s) for s in ("test", "train", "dev")}
        flores, origin = _flores()
        sets["flores_devtest"], sets["flores_dev"] = flores["devtest"], flores["dev"]
        (D_EXT / "origin.txt").write_text(f"MAFAND-MT: {MAFAND_URL}\nFLORES: {origin}\n")
        for name, pairs in sets.items():
            target = D_EXT if name in ("mafand_test", "flores_devtest") else fam
            write_jsonl([{"id": i, "source": name, **p} for i, p in enumerate(pairs)], target / f"{name}.jsonl")
    for name in ("mafand_test", "flores_devtest"):
        rows = read_jsonl(D_EXT / f"{name}.jsonl")
        for side in ("fr", "wo"):
            (D_EXT / f"{name}.{side}").write_text("\n".join(r[side] for r in rows) + "\n", encoding="utf-8")
        print(f"{name}: {len(rows)} pairs   e.g. FR: {rows[0]['fr'][:60]}  |  WO: {rows[0]['wo'][:60]}")


# =============================================================================
# 3. CLEANING AND LEAKAGE-FREE SPLITS
# =============================================================================
WOLOF_CHARS = set("ëéàóñŋ")
FR_STOPWORDS = {"le", "les", "des", "est", "et", "une", "un", "dans", "que", "qui",
                "pour", "pas", "ce", "il", "elle", "nous", "vous", "sont", "avec"}   # "la", "du" are also Wolof words


def fr_stopword_ratio(text):
    toks = re.findall(r"\w+", str(text).lower())
    return sum(t in FR_STOPWORDS for t in toks) / len(toks) if toks else 0.0


def label_rows(df):
    """Add `drop_reason` (None = keep). Thresholds were set after native-speaker inspection."""
    df = df.copy()
    df["source"] = df["source"].fillna(U)
    df["wo"], df["fr"] = df["wo"].fillna(""), df["fr"].fillna("")
    df["wo_n"], df["fr_n"] = df["wo"].map(norm), df["fr"].map(norm)
    df["wo_words"], df["fr_words"] = df["wo"].str.split().str.len(), df["fr"].str.split().str.len()
    df["ratio"] = df["wo"].str.len() / df["fr"].str.len().replace(0, np.nan)
    df["wo_fr_stop"] = df["wo"].map(fr_stopword_ratio)
    df["wo_has_wolof_char"] = df["wo"].map(lambda s: any(c in WOLOF_CHARS for c in s.lower()))
    rules = [
        ("empty", (df["wo_n"] == "") | (df["fr_n"] == "")),
        ("wo_equals_fr", df["wo_n"] == df["fr_n"]),
        ("length_ratio", (df["ratio"] < 0.33) | (df["ratio"] > 3.0)),
        ("too_long", (df["wo_words"] > 100) | (df["fr_words"] > 100)),
        ("untranslated", (df["wo_fr_stop"] > 0.4) & ~df["wo_has_wolof_char"]),
    ]
    df["drop_reason"] = None
    for name, mask in rules:
        df.loc[mask & df["drop_reason"].isna(), "drop_reason"] = name
    alive = df["drop_reason"].isna()
    dup = df[alive].duplicated(subset=["wo_n", "fr_n"], keep="first")
    df.loc[dup[dup].index, "drop_reason"] = "duplicate"
    return df


def heldout_split(clean, rng):
    groups = clean.groupby("fr_n", sort=False)
    gsrc, gsize = groups["source"].first(), groups.size()
    test_keys, dev_keys = [], []
    for src in gsrc.unique():
        keys = gsrc[gsrc == src].index.to_numpy()
        keys = keys[rng.permutation(len(keys))]
        n_test = n_dev = 0
        for k in keys:
            if n_test < TEST_SIZE[src]:
                test_keys.append(k); n_test += gsize[k]
            elif n_dev < DEV_SIZE[src]:
                dev_keys.append(k); n_dev += gsize[k]
            else:
                break
    return clean[clean["fr_n"].isin(set(dev_keys))], clean[clean["fr_n"].isin(set(test_keys))]


def nested_subsets(train, rng):
    train = train.copy()
    train["_rank"] = 0
    for src, idx in train.groupby("source").groups.items():
        train.loc[idx, "_rank"] = rng.permutation(len(idx))
    sizes = train.groupby("source").size()
    return {f: train[train["_rank"] < np.ceil(f * train["source"].map(sizes))].drop(columns="_rank") for f in FRACTIONS}


def clean_and_split(df_raw):
    banner("3. CLEANING AND SPLITS")
    D_PROC.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = df_raw.reset_index(drop=True)
    df.insert(0, "id", df.index)
    df = label_rows(df)
    report = {"dropped_by_rule": df[df["drop_reason"].notna()].groupby(["drop_reason", "source"]).size()
              .unstack(fill_value=0).to_dict(orient="index")}

    ext = {}
    for name in ("mafand_test", "flores_devtest"):
        for side in ("fr", "wo"):
            ext[f"{name}.{side}"] = {norm(l) for l in read_lines(D_EXT / f"{name}.{side}") if l.strip()}
    external = set().union(*ext.values())
    report["external_overlap"] = {}
    for key, sents in ext.items():
        col = "wo_n" if key.endswith(".wo") else "fr_n"
        hit = df[col].isin(sents)
        report["external_overlap"][key] = {"found": int(df.loc[hit, col].nunique()), "total": len(sents),
                                           "by_source": df.loc[hit, "source"].value_counts().to_dict()}
    clean = df[df["drop_reason"].isna()]
    raw = df[df["drop_reason"] != "empty"]
    pool = clean[~(clean["fr_n"].isin(external) | clean["wo_n"].isin(external))]

    dev, test = heldout_split(pool, rng)
    blocked_fr = set(dev["fr_n"]) | set(test["fr_n"]) | external
    blocked_wo = set(dev["wo_n"]) | set(test["wo_n"]) | external
    held = set(dev["id"]) | set(test["id"])

    def block(frame):
        frame = frame[~frame["id"].isin(held)]
        keep = ~(frame["fr_n"].isin(blocked_fr) | frame["wo_n"].isin(blocked_wo))
        return frame[keep], int((~keep).sum())

    train_clean, leak_c = block(clean)
    train_raw, leak_r = block(raw)
    report["leakage_rows_removed"] = {"train_clean": leak_c, "train_raw": leak_r}
    subsets = nested_subsets(train_clean, rng)
    parts = []
    for src, n in subsets[1.0].groupby("source").size().items():
        parts.append(train_raw[train_raw["source"] == src].sample(n=n, random_state=int(rng.integers(1e9))))
    raw_matched = pd.concat(parts)

    assert not (set(subsets[1.0]["fr_n"]) & (set(dev["fr_n"]) | set(test["fr_n"]))), "leakage"
    assert set(subsets[0.25]["id"]) <= set(subsets[0.5]["id"]) <= set(subsets[1.0]["id"]), "not nested"

    outputs = {"dev": dev, "test": test, "train_raw_100": train_raw, "train_raw_matched": raw_matched,
               **{f"train_clean_{int(f * 100)}": s for f, s in subsets.items()}}
    report["splits"] = {}
    for name, frame in outputs.items():
        write_jsonl(frame[["id", "source", "fr", "wo"]].to_dict("records"), D_PROC / f"{name}.jsonl")
        report["splits"][name] = {"total": len(frame), **frame["source"].value_counts().to_dict()}
    (D_REP / "cleaning_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("dropped_by_rule", "leakage_rows_removed", "splits")}, indent=2, default=str))
    print("Overlap with external test sets (distinct sentences found / total):")
    for k, v in report["external_overlap"].items():
        print(f"  {k:22} {v['found']}/{v['total']}  {v['by_source']}")

    # Benchmark family check (MAFAND train/dev, FLORES dev) against the final clean training set
    tr_fr, tr_wo = set(subsets[1.0]["fr_n"]), set(subsets[1.0]["wo_n"])
    fam = {}
    for name in ("mafand_train", "mafand_dev", "flores_dev"):
        rows = read_jsonl(D_EXT / "family" / f"{name}.jsonl")
        fam[name] = {"size": len(rows),
                     "fr_in_train_pct": round(100 * sum(norm(r["fr"]) in tr_fr for r in rows) / len(rows), 1),
                     "wo_in_train_pct": round(100 * sum(norm(r["wo"]) in tr_wo for r in rows) / len(rows), 1)}
    (D_REP / "benchmark_family_overlap.json").write_text(json.dumps(fam, indent=2))
    print("Benchmark train/dev sentences found in the clean training set:", json.dumps(fam))


# =============================================================================
# 4. TOKENIZER AND LENGTH FILTER
# =============================================================================
def train_tokenizer():
    banner("4. SHARED SENTENCEPIECE TOKENIZER")
    out = D_ART / "spm"
    out.mkdir(parents=True, exist_ok=True)
    model = out / "spm_joint_8k.model"
    if not model.exists():
        rows = read_jsonl(D_PROC / "train_clean_100.jsonl")
        corpus = out / "_corpus.txt"
        corpus.write_text("".join(r["fr"].replace("\n", " ") + "\n" + r["wo"].replace("\n", " ") + "\n" for r in rows),
                          encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(out / "spm_joint_8k"), vocab_size=2000 if SMOKE else 8000,
            model_type="unigram", character_coverage=1.0, pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
            input_sentence_size=0, shuffle_input_sentence=False, num_threads=4, minloglevel=2,
            hard_vocab_limit=not SMOKE)
        corpus.unlink()
    sp = spm.SentencePieceProcessor(model_file=str(model))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MT5_NAME)
    dev = read_jsonl(D_PROC / "dev.jsonl")
    stats = {}
    for name, enc in (("ours", lambda t: sp.encode(t)), ("mt5", lambda t: tok(t, add_special_tokens=False)["input_ids"])):
        for side in ("fr", "wo"):
            texts = [r[side] for r in dev]
            pieces = sum(len(enc(t)) for t in texts)
            words = sum(max(1, len(t.split())) for t in texts)
            stats[f"{name}_{side}_fertility"] = round(pieces / words, 3)
    stats["example_baax"] = {"ours": sp.encode("baax", out_type=str), "mt5": tok.tokenize("baax")}
    (D_REP / "tokenizer_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return sp, tok


def length_filter(sp, tok, max_tokens=126):
    banner("4b. LENGTH FILTER (same training pairs for all models)")
    D_FINAL.mkdir(parents=True, exist_ok=True)
    files = sorted(D_PROC.glob("*.jsonl"))
    unique = {}
    for f in files:
        if f.name.startswith("train_"):
            for r in read_jsonl(f):
                unique[r["id"]] = r
    rows = list(unique.values())
    bad = set()
    for side in ("fr", "wo"):
        texts = [r[side] for r in rows]
        for lens in ([len(x) for x in sp.encode(texts)],
                     [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]):
            bad |= {rows[i]["id"] for i, n in enumerate(lens) if n > max_tokens}
    for f in files:
        if f.name.startswith("train_"):
            kept = [r for r in read_jsonl(f) if r["id"] not in bad]
            write_jsonl(kept, D_FINAL / f.name)
            print(f"  {f.name:26} {len(kept)} pairs")
        else:
            shutil.copy(f, D_FINAL / f.name)
    print(f"Removed {len(bad)} over-long training pairs.")


# =============================================================================
# 5. TRAINING THE FROM-SCRATCH MODELS (LSTM, Transformer)
# =============================================================================
def build_model(name, vocab_size, **kwargs):
    return (Seq2SeqLSTM if name == "lstm" else TransformerNMT)(vocab_size, **kwargs)


def make_scheduler(opt, t):
    if t["scheduler"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    w = max(1, t["warmup_steps"])
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / w, math.sqrt(w / (s + 1))))


@torch.no_grad()
def evaluate_dev(model, loader, sp, refs, device, loss_fn):
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for b in loader:
        logits = model(b["src"].to(device), b["src_lens"].to(device), b["tgt_in"].to(device))
        tgt = b["tgt_out"].to(device)
        n = (tgt != PAD_ID).sum().item()
        tot_loss += loss_fn(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).item() * n
        tot_tok += n
    max_len = lambda s: int(EVAL_CFG["max_len_a"] * s + EVAL_CFG["max_len_b"])
    hyps = [sp.decode(h) for h in translate(model, loader, device, max_len, method="greedy")]
    return {"dev_loss": tot_loss / max(1, tot_tok), "dev_chrf": sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score,
            "dev_bleu": sacrebleu.corpus_bleu(hyps, [refs]).score}, hyps


def train_scratch(cfg, run_name, train_file, seed, sp, device):
    run_dir = D_EXP / run_name
    if (run_dir / "DONE").exists():
        print(f"{run_name}: already trained, skipping.")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**cfg, "seed": seed, "train_file": train_file}, indent=2))
    set_seed(seed)
    train_ds = TranslationDataset(D_FINAL / train_file, sp)
    dev_ds = TranslationDataset(D_FINAL / "dev.jsonl", sp)
    dev_refs = [r["wo"] for r in dev_ds.rows]
    sampler = TokenBatchSampler(train_ds, DATA_CFG["max_tokens"], DATA_CFG["max_sentences"], shuffle=True, seed=seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_sampler=TokenBatchSampler(dev_ds, DATA_CFG["max_tokens"],
                                                                   DATA_CFG["max_sentences"], shuffle=False),
                            collate_fn=collate)
    m = dict(cfg["model"]); name = m.pop("name")
    model = build_model(name, sp.get_piece_size(), **m).to(device)
    t = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))), eps=t.get("eps", 1e-8))
    sched = make_scheduler(opt, t)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=t["label_smoothing"])
    start_epoch, step, best, bad_epochs, train_sec = 0, 0, -1.0, 0, 0.0
    if (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, step, best, bad_epochs, train_sec = ck["epoch"] + 1, ck["step"], ck["best"], ck["bad_epochs"], ck["train_sec"]
        print(f"{run_name}: resumed from epoch {ck['epoch']}")
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if "embedding" in n)
    params = {"total": total, "embedding": emb, "non_embedding": total - emb}
    print(f"{run_name}: device={device} params={params} train={len(train_ds)} batches/epoch={len(sampler)}", flush=True)
    t0, stop_reason, epoch = time.time(), "max_epochs", start_epoch - 1
    for epoch in range(start_epoch, t["max_epochs"]):
        model.train()
        sampler.set_epoch(epoch)
        e0 = time.time()
        for b in train_loader:
            logits = model(b["src"].to(device), b["src_lens"].to(device), b["tgt_in"].to(device))
            tgt = b["tgt_out"].to(device)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip_grad"])
            opt.step()
            if t["scheduler"] != "plateau":
                sched.step()
            step += 1
        train_sec += time.time() - e0
        metrics, hyps = evaluate_dev(model, dev_loader, sp, dev_refs, device, loss_fn)
        if t["scheduler"] == "plateau":
            sched.step(metrics["dev_chrf"])
        if metrics["dev_chrf"] > best:
            best, bad_epochs = metrics["dev_chrf"], 0
            torch.save({"model": model.state_dict(), "cfg": cfg}, run_dir / "best.pt")
        elif step >= t.get("warmup_steps", 0):          # do not count stalled epochs during warmup
            bad_epochs += 1
        print(f"  epoch {epoch} step {step} dev chrF++ {metrics['dev_chrf']:.2f} best {best:.2f} "
              f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps({"epoch": epoch, "step": step, **metrics}) + "\n")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "step": step, "best": best, "bad_epochs": bad_epochs, "train_sec": train_sec}, run_dir / "last.pt")
        if bad_epochs >= t["patience"]:
            stop_reason = "early_stopping"; break
        if (time.time() - t0) / 3600 >= t["max_hours"]:
            stop_reason = "max_hours"; break
    (run_dir / "DONE").write_text(json.dumps({"best_dev_chrf": best, "stop_reason": stop_reason, "epochs_run": epoch + 1,
                                              "steps": step, "train_hours": round(train_sec / 3600, 4),
                                              "params": params, "seed": seed}, indent=2))
    (run_dir / "last.pt").unlink(missing_ok=True)                 # keep disk usage down; best.pt is kept
    print(f"{run_name}: done ({stop_reason}), best dev chrF++ {best:.2f}")


def translate_scratch(run_name, sp, device, beam=5):
    run_dir = D_EXP / run_name
    out_dir = run_dir / "hyps"
    out_dir.mkdir(exist_ok=True)
    files = {"test": D_FINAL / "test.jsonl", "mafand_test": D_EXT / "mafand_test.jsonl",
             "flores_devtest": D_EXT / "flores_devtest.jsonl"}
    if all((out_dir / f"{n}.txt").exists() for n in files):
        return
    ck = torch.load(run_dir / "best.pt", map_location=device)
    m = dict(ck["cfg"]["model"]); name = m.pop("name")
    model = build_model(name, sp.get_piece_size(), **m).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    max_len = lambda s: int(EVAL_CFG["max_len_a"] * s + EVAL_CFG["max_len_b"])
    for name, path in files.items():
        ds = TranslationDataset(path, sp, max_src_len=256)
        loader = DataLoader(ds, batch_sampler=TokenBatchSampler(ds, 3000, 64, shuffle=False), collate_fn=collate)
        hyps = [sp.decode(h).replace("\n", " ") for h in translate(model, loader, device, max_len, method="beam", beam=beam)]
        (out_dir / f"{name}.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    print(f"{run_name}: translated test sets")


# =============================================================================
# 6. mT5-small FINE-TUNING (one GPU, effective batch 32) AND NLLB ZERO-SHOT
# =============================================================================
def _compat_kwargs(cls, **kwargs):
    params = inspect.signature(cls.__init__).parameters
    if "eval_strategy" not in params and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return {k: v for k, v in kwargs.items() if k in params}


@torch.no_grad()
def hf_translate(model, tok, sources, batch_size, beams, device, **gen_kwargs):
    model.eval()
    enc = [tok(s, truncation=True, max_length=256)["input_ids"] for s in sources]
    order = sorted(range(len(sources)), key=lambda i: len(enc[i]))
    out = [None] * len(sources)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt").to(device)
        gen = model.generate(**batch, num_beams=beams, max_new_tokens=int(1.5 * batch["input_ids"].shape[1] + 10),
                             length_penalty=1.0, early_stopping=True, **gen_kwargs)
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text.strip().replace("\n", " ")
    return out


def train_mt5(frac):
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed as hf_set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    from datasets import Dataset as HFDataset
    run_name = f"mt5_clean{frac}"
    run_dir = D_EXP / run_name
    if (run_dir / "summary.json").exists() and all((run_dir / "hyps" / f"{n}.txt").exists() for n in EVAL_SETS):
        print(f"{run_name}: already done, skipping.")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MT5_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MT5_NAME)
    n_total = sum(p.numel() for p in model.parameters())
    mats = {id(m.weight): m.weight for m in (model.get_input_embeddings(), model.get_output_embeddings())}
    n_emb = sum(w.numel() for w in mats.values())
    train_rows = read_jsonl(D_FINAL / f"train_clean_{frac}.jsonl")
    if SMOKE:
        train_rows = train_rows[:300]
    dev_rows = read_jsonl(D_FINAL / "dev.jsonl")
    dev_refs = [r["wo"] for r in dev_rows]

    def encode(batch):
        x = tok(batch["fr"], max_length=128, truncation=True)
        x["labels"] = tok(text_target=batch["wo"], max_length=128, truncation=True)["input_ids"]
        return x
    mk = lambda rows: HFDataset.from_list([{"fr": r["fr"], "wo": r["wo"]} for r in rows]).map(
        encode, batched=True, remove_columns=["fr", "wo"])
    train_ds, dev_ds = mk(train_rows), mk(dev_rows)

    def compute_metrics(p):
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        preds = np.where(preds < 0, tok.pad_token_id, preds)
        hyps = [h.strip() for h in tok.batch_decode(preds, skip_special_tokens=True)]
        return {"chrf": sacrebleu.corpus_chrf(hyps, [dev_refs], word_order=2).score,
                "bleu": sacrebleu.corpus_bleu(hyps, [dev_refs]).score}

    use_cuda = torch.cuda.is_available()
    args = Seq2SeqTrainingArguments(**_compat_kwargs(
        Seq2SeqTrainingArguments, output_dir=str(run_dir / "checkpoints"),
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="chrf",
        greater_is_better=True, save_total_limit=2, predict_with_generate=True, generation_num_beams=1,
        generation_max_length=202, learning_rate=5e-4, lr_scheduler_type="linear", warmup_steps=10 if SMOKE else 500,
        weight_decay=0.01, optim="adamw_torch", per_device_train_batch_size=8, per_device_eval_batch_size=16,
        gradient_accumulation_steps=4, num_train_epochs=1 if SMOKE else 15, group_by_length=True,
        fp16=False, bf16=False, logging_steps=100, report_to="none", seed=SEED,
        dataloader_num_workers=2 if use_cuda else 0, use_cpu=not use_cuda and not torch.backends.mps.is_available()))
    trainer = Seq2SeqTrainer(**_compat_kwargs(
        Seq2SeqTrainer, model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model), compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)], tokenizer=tok, processing_class=tok))
    ckpt_dir = run_dir / "checkpoints"
    last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    train_hours = (time.time() - t0) / 3600
    history = [h for h in trainer.state.log_history if "eval_chrf" in h]
    device = trainer.model.device
    (run_dir / "hyps").mkdir(exist_ok=True)
    for name, path in (("test", D_FINAL / "test.jsonl"), ("mafand_test", D_EXT / "mafand_test.jsonl"),
                       ("flores_devtest", D_EXT / "flores_devtest.jsonl")):
        rows = read_jsonl(path)
        hyps = hf_translate(trainer.model, tok, [r["fr"] for r in rows], 32, 5, device)
        (run_dir / "hyps" / f"{name}.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({
        "run": run_name, "train_pairs": len(train_rows), "best_dev_chrf_greedy": max((h["eval_chrf"] for h in history), default=None),
        "epochs_run": len(history), "train_hours": round(result.metrics.get("train_runtime", train_hours * 3600) / 3600, 3),
        "hardware": torch.cuda.get_device_name(0) if use_cuda else str(device),
        "params_total": n_total, "params_embedding": n_emb}, indent=2))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"{run_name}: done")


def run_nllb():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    run_dir = D_EXP / "nllb_zeroshot"
    if all((run_dir / "hyps" / f"{n}.txt").exists() for n in EVAL_SETS):
        print("nllb_zeroshot: already done, skipping.")
        return
    (run_dir / "hyps").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(NLLB_NAME, src_lang="fra_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_NAME).to(device)          # fp32
    tgt = tok.convert_tokens_to_ids("wol_Latn")
    for name, path in (("test", D_FINAL / "test.jsonl"), ("mafand_test", D_EXT / "mafand_test.jsonl"),
                       ("flores_devtest", D_EXT / "flores_devtest.jsonl")):
        rows = read_jsonl(path)
        hyps = hf_translate(model, tok, [r["fr"] for r in rows], 32, 5, device, forced_bos_token_id=tgt)
        (run_dir / "hyps" / f"{name}.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({"model": NLLB_NAME, "params_total":
                                                      sum(p.numel() for p in model.parameters())}, indent=2))
    print("nllb_zeroshot: done")


# =============================================================================
# 7. SCORING: chrF++, BLEU, repetition, per source, seeds, significance, cost
# =============================================================================
CHRF_PP, BLEU_M = CHRF(word_order=2), BLEU()
LOOP_RE = re.compile(r"(\b\w+\b)(?:[\s-]+\1\b){2,}")    # a word 3+ times in a row (2x is natural Wolof reduplication)
NAME_RE = re.compile(r"^(lstm|transformer|mt5)_(clean25|clean50|clean100|raw100|rawmatched)(?:_s(\d+))?$")


def corpus_scores(hyps, refs):
    return {"chrf": CHRF_PP.corpus_score(hyps, [refs]).score, "bleu": BLEU_M.corpus_score(hyps, [refs]).score,
            "repeat_pct": 100 * sum(bool(LOOP_RE.search(h)) for h in hyps) / max(1, len(hyps))}


def paired_bootstrap(hyps_a, hyps_b, refs, n_boot=1000, seed=12345):
    sa = np.array(CHRF_PP._extract_corpus_statistics(hyps_a, [refs]))
    sb = np.array(CHRF_PP._extract_corpus_statistics(hyps_b, [refs]))
    score = lambda s: CHRF_PP._compute_score_from_stats(list(s)).score
    rng = np.random.default_rng(seed)
    n = len(refs)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas.append(score(sb[idx].sum(0)) - score(sa[idx].sum(0)))
    deltas = np.array(deltas)
    return {"delta": float(score(sb.sum(0)) - score(sa.sum(0))), "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)), "p_value": float((deltas <= 0).mean())}


def score_all():
    banner("7. SCORING")
    D_RES.mkdir(exist_ok=True)
    refs = {"test": read_jsonl(D_FINAL / "test.jsonl"), "mafand_test": read_jsonl(D_EXT / "mafand_test.jsonl"),
            "flores_devtest": read_jsonl(D_EXT / "flores_devtest.jsonl")}
    runs = []
    for d in sorted(D_EXP.glob("*/hyps")):
        name = d.parent.name
        if name == "nllb_zeroshot":
            runs.append({"run": name, "model": "nllb", "data": "zeroshot", "seed": 0, "dir": d.parent}); continue
        m = NAME_RE.match(name)
        if m:
            runs.append({"run": name, "model": m.group(1), "data": m.group(2), "seed": int(m.group(3) or SEED), "dir": d.parent})
    rows, cache = [], {}
    for r in runs:
        base = {k: r[k] for k in ("run", "model", "data", "seed")}
        for set_name, ref_rows in refs.items():
            path = r["dir"] / "hyps" / f"{set_name}.txt"
            if not path.exists():
                continue
            hyps = read_lines(path)
            assert len(hyps) == len(ref_rows), f"{path}: wrong number of lines"
            cache[(r["run"], set_name)] = hyps
            ref_text = [x["wo"] for x in ref_rows]
            rows.append({**base, "set": set_name, "source": "ALL", **corpus_scores(hyps, ref_text)})
            if set_name == "test":
                per = []
                for src in sorted({x["source"] for x in ref_rows}):
                    idx = [i for i, x in enumerate(ref_rows) if x["source"] == src]
                    s = corpus_scores([hyps[i] for i in idx], [ref_text[i] for i in idx])
                    per.append(s)
                    rows.append({**base, "set": "test", "source": src, **s})
                rows.append({**base, "set": "test", "source": "MACRO_AVG",
                             **{k: statistics.mean(p[k] for p in per) for k in ("chrf", "bleu", "repeat_pct")}})
    pd.DataFrame(rows).round(2).to_csv(D_RES / "scores_runs.csv", index=False)

    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["data"], row["set"], row["source"])].append(row)
    summary = []
    for (model, data, set_name, src), g in sorted(groups.items()):
        rec = {"model": model, "data": data, "set": set_name, "source": src, "n_seeds": len(g)}
        for k in ("chrf", "bleu", "repeat_pct"):
            v = [x[k] for x in g]
            rec[f"{k}_mean"] = round(statistics.mean(v), 2)
            rec[f"{k}_std"] = round(statistics.stdev(v), 2) if len(v) > 1 else ""
        summary.append(rec)
    pd.DataFrame(summary).to_csv(D_RES / "scores_summary.csv", index=False)

    print(f"\n{'model':12} {'data':11} {'set':15} {'chrF++':>14} {'BLEU':>14} {'loops%':>7} seeds")
    for s in summary:
        if (s["set"] == "test" and s["source"] == "MACRO_AVG") or (s["set"] != "test" and s["source"] == "ALL"):
            pm = lambda k: f"{s[k + '_mean']:6.2f}" + (f" ± {s[k + '_std']:4.2f}" if s[k + "_std"] != "" else "       ")
            label = "test(macro)" if s["set"] == "test" else s["set"]
            print(f"{s['model']:12} {s['data']:11} {label:15} {pm('chrf'):>14} {pm('bleu'):>14} "
                  f"{s['repeat_pct_mean']:7.2f} {s['n_seeds']}")

    print("\nPer source of the in-corpus test set (chrF++, mean over seeds):")
    for s in summary:
        if s["set"] == "test" and s["source"] not in ("ALL", "MACRO_AVG") and s["data"] in ("clean100", "zeroshot"):
            print(f"  {s['model']:12} {s['source'][:42]:42} {s['chrf_mean']:6.2f}")

    # Paired bootstrap for every seed pair; robust = significant in the same direction for all pairs
    runs_of = defaultdict(dict)
    for r in runs:
        runs_of[(r["model"], r["data"])][r["seed"]] = r["run"]

    def seed_pairs(a, b):
        sa, sb = runs_of.get(a, {}), runs_of.get(b, {})
        if not sa or not sb:
            return []
        if len(sa) == 1 or len(sb) == 1:
            return [(x, y) for x in sa.values() for y in sb.values()]
        return [(sa[k], sb[k]) for k in sorted(set(sa) & set(sb))]

    comps = [((a, d), (b, d), f"{b} vs {a}", d) for a, b in [("lstm", "transformer"), ("lstm", "mt5"), ("transformer", "mt5")]
             for d in ("clean25", "clean50", "clean100")]
    comps += [(("transformer", base), ("transformer", "clean100"), f"clean100 vs {base}", "transformer")
              for base in ("raw100", "rawmatched")]
    sig = []
    print(f"\n{'set':15} {'comparison (B vs A)':26} {'data':12} {'mean Δ':>7}  better/worse/pairs  verdict")
    for set_name, ref_rows in refs.items():
        ref_text = [x["wo"] for x in ref_rows]
        for a, b, label, data in comps:
            res = [paired_bootstrap(cache[(ra, set_name)], cache[(rb, set_name)], ref_text)
                   for ra, rb in seed_pairs(a, b) if (ra, set_name) in cache and (rb, set_name) in cache]
            if not res:
                continue
            better, worse = sum(r["p_value"] < 0.05 for r in res), sum(r["p_value"] > 0.95 for r in res)
            verdict = ("B better (all pairs)" if better == len(res) else "B worse (all pairs)" if worse == len(res)
                       else "inconsistent / no robust difference")
            md = statistics.mean(r["delta"] for r in res)
            sig.append({"set": set_name, "comparison": label, "data": data, "n_pairs": len(res), "mean_delta": round(md, 2),
                        "sig_better": better, "sig_worse": worse, "verdict": verdict})
            print(f"{set_name:15} {label:26} {data:12} {md:7.2f}  {better}/{worse}/{len(res):<14} {verdict}")
    pd.DataFrame(sig).to_csv(D_RES / "significance_summary.csv", index=False)

    cost = []
    for r in runs:
        if (r["dir"] / "DONE").exists():
            d = json.loads((r["dir"] / "DONE").read_text())
            cost.append({"run": r["run"], "params_total": d["params"]["total"], "params_non_embedding": d["params"]["non_embedding"],
                         "epochs": d["epochs_run"], "train_hours": d["train_hours"], "stop_reason": d["stop_reason"]})
        elif (r["dir"] / "summary.json").exists() and r["model"] == "mt5":
            d = json.loads((r["dir"] / "summary.json").read_text())
            cost.append({"run": r["run"], "params_total": d["params_total"], "params_non_embedding": d["params_total"] - d["params_embedding"],
                         "epochs": d["epochs_run"], "train_hours": d["train_hours"], "stop_reason": "early stopping or 15-epoch budget"})
    pd.DataFrame(cost).to_csv(D_RES / "training_cost.csv", index=False)
    (D_RES / "signatures.txt").write_text(f"chrF++: {CHRF_PP.get_signature()}\nBLEU:   {BLEU_M.get_signature()}\n"
                                          "Paired bootstrap: 1000 resamples, seed 12345, chrF++\n")
    print("\nTraining cost (hours per run):")
    for c in cost:
        print(f"  {c['run']:28} {c['train_hours']:>7} h  {c['epochs']} epochs  ({c['stop_reason']})")


# =============================================================================
# 8. HUMAN EVALUATION (ratings by a native speaker; this step only recomputes the statistics)
# =============================================================================
def human_eval():
    banner("8. HUMAN EVALUATION STATISTICS")
    sheet, key_path = Path("human_eval/rating_sheet.csv"), Path("human_eval/key.json")
    if not key_path.exists():
        key_path = Path("human_eval/.key.json")
    if not sheet.exists() or not key_path.exists():
        print("human_eval/rating_sheet.csv or key.json not found: skipping.")
        return
    key = {k["item"]: k for k in json.loads(key_path.read_text())}
    ratings, comments, texts = {}, {}, {}
    with open(sheet, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ratings[int(row["item"])] = (int(row["adequacy_1to5"]), int(row["fluency_1to5"]))
            except ValueError:
                print(f"  item {row['item']} has no rating: it is left out")
                continue
            comments[int(row["item"])] = (row.get("comment") or "").strip().lower()
            texts[int(row["item"])] = row["wolof_translation"]
    systems = ["lstm", "transformer", "mt5"]
    key = {i: k for i, k in key.items() if i in ratings}
    main = [k for k in key.values() if not k["is_repeat"]]
    res = {"per_system": {}, "per_source": {}, "wilcoxon_p": {}}
    for s in systems:
        r = [ratings[k["item"]] for k in main if k["system"] == s]
        res["per_system"][s] = {"adequacy": round(statistics.mean(x[0] for x in r), 2),
                                "fluency": round(statistics.mean(x[1] for x in r), 2), "n": len(r)}
        for src in sorted({k["source"] for k in main}):
            rs = [ratings[k["item"]] for k in main if k["system"] == s and k["source"] == src]
            res["per_source"][f"{s} | {src.split('/')[0]}"] = {"adequacy": round(statistics.mean(x[0] for x in rs), 2),
                                                               "fluency": round(statistics.mean(x[1] for x in rs), 2)}
    from scipy.stats import wilcoxon
    for a, b in combinations(systems, 2):
        for dim, dname in ((0, "adequacy"), (1, "fluency")):
            pa = {k["sent"]: ratings[k["item"]][dim] for k in main if k["system"] == a}
            pb = {k["sent"]: ratings[k["item"]][dim] for k in main if k["system"] == b}
            common = sorted(set(pa) & set(pb))
            xa, xb = [pa[i] for i in common], [pb[i] for i in common]
            res["wilcoxon_p"][f"{a} vs {b} ({dname})"] = 1.0 if xa == xb else float(wilcoxon(xa, xb).pvalue)
    diffs = []
    for k in key.values():
        if k["is_repeat"]:
            o = next((m for m in main if m["sent"] == k["sent"] and m["system"] == k["system"]), None)
            if o is None:
                continue
            diffs.append([abs(ratings[k["item"]][d] - ratings[o["item"]][d]) for d in (0, 1)])
    res["self_consistency"] = {"exact_agreement": round(sum(d[0] == 0 for d in diffs) / len(diffs), 2),
                               "mean_abs_diff": round(statistics.mean(d[0] for d in diffs), 2)}
    groups = [("wholly wrong", r"^\s*(wrong|incorrect)\s*\.?\s*$"), ("incomprehensible", r"incomprehensible|hard to understand"),
              ("part mistranslated", r"mistranslat|badly|part.{0,20}(wrong|not correct|mistranslat)|chang\w* the meaning|is wrong|not correct|incorrect"),
              ("missing content", r"missing|incomplete|only .{0,30}(translated|good|correct)"),
              ("name / number", r"\bname\b|\bdate\b|number (is|was) (wrong|not|incorrect)"), ("pronoun error", r"pronoun"),
              ("unnatural", r"natural")]
    err = {s: {g: 0 for g, _ in groups} for s in systems}
    for k in main:
        c = comments[k["item"]]
        hit = [g for g, rx in groups if c and re.search(rx, c)]
        for g in (["wholly wrong"] if "wholly wrong" in hit else hit):
            err[k["system"]][g] += 1
    res["error_counts"] = err
    (D_RES / "human_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


# =============================================================================
# MAIN
# =============================================================================
def main():
    t_start = time.time()
    for d in (D_RAW, D_PROC, D_FINAL, D_EXT, D_ART, D_EXP, D_RES, D_REP):
        d.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"French->Wolof NMT pipeline. Device for LSTM/Transformer: {device}. Smoke mode: {SMOKE}")
    if not SMOKE:
        print("Full reproduction. Expected time: about 1 day with a GPU (mT5 alone: ~17 GPU-hours on Tesla T4s). "
              "The script can be stopped and restarted: finished steps are skipped.")
    df = load_corpus()
    audit(df)
    fetch_external()
    if not (D_PROC / "train_clean_100.jsonl").exists():
        clean_and_split(df)
    if SMOKE:   # tiny training sets for the quick check
        for f in D_PROC.glob("train_*.jsonl"):
            write_jsonl(read_jsonl(f)[:1500], f)
        for name in ("mafand_test", "flores_devtest"):
            write_jsonl(read_jsonl(D_EXT / f"{name}.jsonl")[:40], D_EXT / f"{name}.jsonl")
    sp, mt5_tok = train_tokenizer()
    if not (D_FINAL / "train_clean_100.jsonl").exists():
        length_filter(sp, mt5_tok)

    banner("5. TRAINING LSTM AND TRANSFORMER (from scratch)")
    jobs = [(LSTM_CFG, f"lstm_clean{p}_s{s}", f"train_clean_{p}.jsonl", s) for s in TRAIN_SEEDS for p in (100, 50, 25)]
    jobs += [(TRANSFORMER_CFG, f"transformer_{d.replace('_', '')}_s{s}", f"train_{d}.jsonl", s)
             for s in TRAIN_SEEDS for d in ("clean_100", "clean_50", "clean_25", "raw_100", "raw_matched")]
    for cfg, run, train_file, seed in jobs:
        train_scratch(cfg, run, train_file, seed, sp, device)
        translate_scratch(run, sp, device)

    banner("6. mT5-small FINE-TUNING AND NLLB-200 ZERO-SHOT")
    for frac in (25, 50, 100):
        train_mt5(frac)
    if not SKIP_NLLB:
        run_nllb()

    score_all()
    human_eval()
    print(f"\nAll done in {(time.time() - t_start) / 3600:.2f} h. Results are in results/ (CSV) and were printed above.")


if __name__ == "__main__":
    main()
