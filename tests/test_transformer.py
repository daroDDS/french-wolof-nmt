"""
Unit tests for the from-scratch Transformer.
Run from the project root:   python -m pytest tests -q
"""

import math

import torch

from src.data import BOS_ID, EOS_ID, PAD_ID
from src.decode import beam_search, greedy
from src.models.transformer import MultiHeadAttention, PositionalEncoding, TransformerNMT, causal_mask

V = 50


def small_model():
    torch.manual_seed(0)
    return TransformerNMT(V, d_model=32, n_heads=4, d_ff=64, enc_layers=2, dec_layers=2,
                          dropout=0.0, attn_dropout=0.0).eval()


def batch():
    src = torch.tensor([[5, 6, 7, EOS_ID, PAD_ID, PAD_ID],
                        [8, 9, 10, 11, 12, EOS_ID]])
    lens = torch.tensor([4, 6])
    tgt_in = torch.tensor([[BOS_ID, 20, 21, PAD_ID],
                           [BOS_ID, 22, 23, 24]])
    return src, lens, tgt_in


# --- components ---------------------------------------------------------------
def test_attention_weights_are_distributions_and_respect_mask():
    torch.manual_seed(0)
    mha = MultiHeadAttention(16, 4, 0.0)
    x = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool).view(2, 1, 1, 5)
    out = mha(x, x, x, mask)
    w = mha.last_weights                                  # (B, h, 5, 5)
    assert out.shape == (2, 5, 16)
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
    assert w[0, :, :, 3:].abs().max() == 0                # padded keys get zero weight


def test_causal_mask_shape_and_values():
    m = causal_mask(4, "cpu")[0, 0]
    assert m.tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]


def test_positional_encoding_formula():
    pe = PositionalEncoding(8, max_len=10).pe
    pos, i = 3, 1                                          # dimension 2i = 2
    assert math.isclose(pe[pos, 2 * i].item(), math.sin(pos / 10000 ** (2 * i / 8)), rel_tol=1e-5)
    assert math.isclose(pe[pos, 2 * i + 1].item(), math.cos(pos / 10000 ** (2 * i / 8)), rel_tol=1e-5)


# --- full model -----------------------------------------------------------------
def test_output_shape_and_tied_embeddings():
    m = small_model()
    src, lens, tgt_in = batch()
    assert m(src, lens, tgt_in).shape == (2, 4, V)
    # tied: no separate output matrix exists
    assert not any(p.shape == (V, 32) and n != "embedding.weight" for n, p in m.named_parameters())


def test_padding_does_not_change_the_result():
    m = small_model()
    src, lens, tgt_in = batch()
    with torch.no_grad():
        batched = m(src, lens, tgt_in)[0, :3]
        alone = m(src[:1, :4], lens[:1], tgt_in[:1, :3])[0]
    assert torch.allclose(batched, alone, atol=1e-5)


def test_causal_mask_blocks_the_future():
    """Changing future target tokens must not change the predictions at earlier positions."""
    m = small_model()
    src, lens, tgt_in = batch()
    changed = tgt_in.clone()
    changed[:, 2:] = 30
    with torch.no_grad():
        a, b = m(src, lens, tgt_in), m(src, lens, changed)
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-5)  # positions 0-1 unaffected
    assert not torch.allclose(a[:, 2:], b[:, 2:])         # later positions do change


def test_step_by_step_equals_teacher_forcing():
    m = small_model()
    src, lens, tgt_in = batch()
    with torch.no_grad():
        full = torch.log_softmax(m(src, lens, tgt_in), -1)
        mem = m.encode(src, lens)
        for t in range(tgt_in.size(1)):
            step, _ = m.decode_step(tgt_in[:, : t + 1], mem)
            assert torch.allclose(step, full[:, t], atol=1e-5)


def test_beam_of_one_equals_greedy():
    m = small_model()
    src, lens, _ = batch()
    assert beam_search(m, src, lens, max_len=8, beam=1) == greedy(m, src, lens, max_len=8)


def test_beam_runs():
    m = small_model()
    src, lens, _ = batch()
    out = beam_search(m, src, lens, max_len=8, beam=4)
    assert len(out) == 2 and all(t not in (BOS_ID, EOS_ID, PAD_ID) for x in out for t in x)
