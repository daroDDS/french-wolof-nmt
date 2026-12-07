"""
Phase 2, Step 4 — Train the shared SentencePiece tokenizer (LSTM + Transformer)
and compare tokenizer fertility with mT5's tokenizer.

Trains ONLY on data/processed/train_clean_100.jsonl (both French and Wolof sides).

Outputs:
    artifacts/spm/spm_joint_8k.model / .vocab
    reports/tokenizer/tokenizer_stats.json

Usage:
    python scripts/train_tokenizer.py
    python scripts/train_tokenizer.py --vocab-size 16000      # to compare sizes
"""

import argparse
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm

# Fixed special-token ids, shared by both from-scratch models.
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def train(train_path: Path, out_dir: Path, vocab_size: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(train_path)
    corpus = out_dir / "_spm_train_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(r["fr"].replace("\n", " ") + "\n")
            f.write(r["wo"].replace("\n", " ") + "\n")
    prefix = out_dir / f"spm_joint_{vocab_size // 1000}k"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=1.0,          # keep ë, ñ, ŋ ... never map them to <unk>
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        # All sentences are used and not shuffled, so the same input file
        # always gives the same tokenizer (reproducibility).
        input_sentence_size=0,
        shuffle_input_sentence=False,
        num_threads=4,
    )
    corpus.unlink()                      # temporary file, no need to keep it
    return prefix.with_suffix(".model")


def stats_for(encode, texts) -> dict:
    """Fertility = subword pieces per whitespace word; also sequence-length percentiles."""
    n_words = n_pieces = n_unk_texts = 0
    lengths = []
    for t in texts:
        pieces = encode(t)
        n_words += max(1, len(t.split()))
        n_pieces += len(pieces)
        lengths.append(len(pieces))
    lengths = np.array(lengths)
    return {
        "fertility": round(n_pieces / n_words, 3),
        "len_p50": int(np.percentile(lengths, 50)),
        "len_p95": int(np.percentile(lengths, 95)),
        "len_p99": int(np.percentile(lengths, 99)),
        "len_max": int(lengths.max()),
        "pct_over_128": round(float((lengths > 128).mean() * 100), 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/processed/train_clean_100.jsonl")
    p.add_argument("--dev", default="data/processed/dev.jsonl")
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--out", default="artifacts/spm")
    p.add_argument("--report", default="reports/tokenizer")
    a = p.parse_args()

    model_path = train(Path(a.train), Path(a.out), a.vocab_size)
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    print(f"Trained {model_path} (vocab {sp.get_piece_size()})")

    # Sanity: decode(encode(x)) must give back the text (up to normalisation)
    dev = read_jsonl(a.dev)
    sample = dev[0]["wo"]
    print("example  :", sample)
    print("pieces   :", sp.encode(sample, out_type=str))
    print("roundtrip:", sp.decode(sp.encode(sample)))

    unk = lambda texts: round(100 * sum(UNK_ID in sp.encode(t) for t in texts) / len(texts), 3)
    report = {"model": str(model_path), "vocab_size": sp.get_piece_size(), "ours": {}, "mt5": {}}
    for side in ("fr", "wo"):
        texts = [r[side] for r in dev]
        report["ours"][side] = stats_for(lambda t: sp.encode(t), texts)
        report["ours"][side]["pct_sentences_with_unk"] = unk(texts)
        # Per-source fertility on the Wolof side (domains differ a lot)
        if side == "wo":
            for src in sorted({r["source"] for r in dev}):
                st = [r["wo"] for r in dev if r["source"] == src]
                report["ours"][f"wo[{src}]"] = stats_for(lambda t: sp.encode(t), st)

    # mT5 tokenizer comparison (needs: pip install transformers sentencepiece protobuf)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("google/mt5-small")
        for side in ("fr", "wo"):
            texts = [r[side] for r in dev]
            report["mt5"][side] = stats_for(lambda t: tok(t, add_special_tokens=False)["input_ids"], texts)
        print("mT5 pieces:", tok.tokenize(sample))
    except Exception as e:
        report["mt5"] = f"skipped: {type(e).__name__}: {e}"

    Path(a.report).mkdir(parents=True, exist_ok=True)
    with open(Path(a.report) / "tokenizer_stats.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
