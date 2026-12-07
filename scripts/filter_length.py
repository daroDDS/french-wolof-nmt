"""
Phase 2, Step 5 — Remove over-long TRAINING pairs, identically for all models.

A pair is dropped if, under EITHER tokenizer (our SentencePiece or mT5's),
the French or Wolof side has more than --max-tokens content tokens.
Using both tokenizers keeps exactly the same training pairs for all 3 models.

Dev/test files are copied unchanged: we never filter evaluation data.

Input : data/processed/*.jsonl
Output: data/final/*.jsonl  (+ reports/length_filter.json)

Usage:  python scripts/filter_length.py
"""

import argparse
import json
import shutil
from pathlib import Path

import sentencepiece as spm


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def too_long_ids(rows, encoders, max_tokens):
    """Return ids of rows where any side is longer than max_tokens under any encoder."""
    bad = set()
    fr = [r["fr"] for r in rows]
    wo = [r["wo"] for r in rows]
    for name, enc in encoders.items():
        for side, texts in (("fr", fr), ("wo", wo)):
            lengths = enc(texts)
            bad |= {rows[i]["id"] for i, n in enumerate(lengths) if n > max_tokens}
    return bad


def make_encoders(spm_path):
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    encoders = {"ours": lambda texts: [len(x) for x in sp.encode(texts)]}
    from transformers import AutoTokenizer          # required: mT5 must see the same pairs
    tok = AutoTokenizer.from_pretrained("google/mt5-small")
    encoders["mt5"] = lambda texts: [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]
    return encoders


def run(in_dir: Path, out_dir: Path, encoders, max_tokens: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.jsonl"))
    train_files = [f for f in files if f.name.startswith("train_")]

    # Tokenize each distinct row once (rows are shared across train files)
    unique = {}
    for f in train_files:
        for r in read_jsonl(f):
            unique[r["id"]] = r
    bad = too_long_ids(list(unique.values()), encoders, max_tokens)

    report = {"max_tokens": max_tokens, "distinct_train_rows": len(unique),
              "distinct_rows_dropped": len(bad), "files": {}}
    for f in files:
        if f in train_files:
            rows = read_jsonl(f)
            kept = [r for r in rows if r["id"] not in bad]
            write_jsonl(kept, out_dir / f.name)
            report["files"][f.name] = {"before": len(rows), "after": len(kept)}
        else:
            shutil.copy(f, out_dir / f.name)            # dev / test: unchanged
            report["files"][f.name] = "copied unchanged"
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", default="data/processed")
    p.add_argument("--out-dir", default="data/final")
    p.add_argument("--spm", default="artifacts/spm/spm_joint_8k.model")
    # 126 content tokens + BOS/EOS = 128 positions
    p.add_argument("--max-tokens", type=int, default=126)
    a = p.parse_args()

    report = run(Path(a.in_dir), Path(a.out_dir), make_encoders(a.spm), a.max_tokens)
    Path("reports").mkdir(exist_ok=True)
    with open("reports/length_filter.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
