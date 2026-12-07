"""
Greedy and beam-search decoding, shared by the LSTM and the Transformer.

Both models expose: encode, decode_step, repeat_memory, reorder_state.
"""

import torch

from src.data import BOS_ID, EOS_ID, PAD_ID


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
