"""
Unit tests for the LSTM model and the shared decoding code.
Run from the project root:   python -m pytest tests -q
"""

import torch

from src.data import BOS_ID, EOS_ID, PAD_ID
from src.decode import beam_search, greedy
from src.models.lstm import Seq2SeqLSTM

V = 50


def small_model():
    torch.manual_seed(0)
    return Seq2SeqLSTM(V, emb_dim=16, enc_hidden=8, layers=2, dropout=0.0).eval()


def batch():
    # two sentences of different lengths; the first is padded
    src = torch.tensor([[5, 6, 7, EOS_ID, PAD_ID, PAD_ID],
                        [8, 9, 10, 11, 12, EOS_ID]])
    lens = torch.tensor([4, 6])
    tgt_in = torch.tensor([[BOS_ID, 20, 21, PAD_ID],
                           [BOS_ID, 22, 23, 24]])
    return src, lens, tgt_in


def test_output_shape():
    src, lens, tgt_in = batch()
    logits = small_model()(src, lens, tgt_in)
    assert logits.shape == (2, 4, V)


def test_padding_does_not_change_the_result():
    """Sentence 0 alone must give the same output as sentence 0 inside a padded batch."""
    m = small_model()
    src, lens, tgt_in = batch()
    with torch.no_grad():
        batched = m(src, lens, tgt_in)[0, :3]
        alone = m(src[:1, :4], lens[:1], tgt_in[:1, :3])[0]
    assert torch.allclose(batched, alone, atol=1e-5)


def test_attention_ignores_padding():
    m = small_model()
    src, lens, tgt_in = batch()
    mem = m.encode(src, lens)
    s, _ = m.decoder.rnn(m.embedding(tgt_in), (mem["h0"], mem["c0"]))
    _, alpha = m.decoder.attention(s, mem["keys"], mem["values"], mem["mask"])
    assert torch.allclose(alpha.sum(-1), torch.ones(2, 4), atol=1e-5)    # a distribution
    assert alpha[0, :, 4:].abs().max() == 0                               # zero on <pad>


def test_step_by_step_equals_teacher_forcing():
    """Decoding one token at a time must reproduce the parallel (teacher-forced) computation."""
    m = small_model()
    src, lens, tgt_in = batch()
    with torch.no_grad():
        full = torch.log_softmax(m(src, lens, tgt_in), -1)
        mem, state = m.encode(src, lens), None
        for t in range(tgt_in.size(1)):
            step, state = m.decode_step(tgt_in[:, : t + 1], mem, state)
            assert torch.allclose(step, full[:, t], atol=1e-5)


def test_beam_of_one_equals_greedy():
    m = small_model()
    src, lens, _ = batch()
    assert beam_search(m, src, lens, max_len=8, beam=1) == greedy(m, src, lens, max_len=8)


def test_beam_runs_and_stops():
    m = small_model()
    src, lens, _ = batch()
    out = beam_search(m, src, lens, max_len=8, beam=4)
    assert len(out) == 2 and all(len(x) <= 8 for x in out)
    assert all(t not in (BOS_ID, EOS_ID, PAD_ID) for x in out for t in x)
