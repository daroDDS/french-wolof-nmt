"""
Transformer encoder-decoder (Vaswani et al., 2017), implemented from basic layers.

Only nn.Linear, nn.Embedding, nn.LayerNorm and nn.Dropout come from PyTorch.
Attention, positional encoding, layers, masks and the model are written here.
We do NOT use nn.Transformer or nn.MultiheadAttention.

Design choices (see report):
  * Pre-LN: LayerNorm before each sub-block (more stable from scratch than the original Post-LN)
  * One shared embedding matrix for encoder input, decoder input and output projection
  * Sinusoidal positional encoding

Shapes: B batch, S source len, T target len, d model dim, h heads, d_k = d / h

Same decoding interface as the LSTM:
    encode(src, src_lens) -> memory
    decode_step(ys, memory, state) -> log-probs (B, V), state
    repeat_memory(memory, k), reorder_state(state, index)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import PAD_ID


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
