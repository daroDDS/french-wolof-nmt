"""
Seq2Seq LSTM with Luong ("general") attention, built from PyTorch building blocks.

Shapes:  B = batch, S = source length, T = target length, V = vocab size
         He = encoder hidden size per direction, Hd = decoder hidden size (= 2*He)

Interface shared with the Transformer (used by src/decode.py):
    encode(src, src_lens)               -> memory (dict)
    decode_step(ys, memory, state)      -> log-probs for the next token (B, V), new state
    repeat_memory(memory, k)            -> memory expanded for beam search
    reorder_state(state, index)         -> state reordered after a beam step
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.data import PAD_ID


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
