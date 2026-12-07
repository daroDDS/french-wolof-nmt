"""
Translate the evaluation sets with a trained from-scratch model (beam search).

    python -m src.translate --run experiments/transformer_clean100_s13
    python -m src.translate --run experiments/lstm_clean25_s21 --sets test mafand_test

Uses <run>/best.pt and writes one line per sentence to <run>/hyps/<set>.txt,
the same format the mT5 script produces, so one scoring script handles all models.
"""

import argparse
import time
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import DataLoader

from src.data import TokenBatchSampler, TranslationDataset, collate
from src.decode import translate
from src.models import build_model
from src.train import pick_device

EVAL_FILES = {
    "dev": "data/final/dev.jsonl",
    "test": "data/final/test.jsonl",
    "mafand_test": "data/external/mafand_test.jsonl",
    "flores_devtest": "data/external/flores_devtest.jsonl",
}


def load_model(run_dir: Path, device):
    ck = torch.load(run_dir / "best.pt", map_location=device)
    cfg = ck["cfg"]
    sp = spm.SentencePieceProcessor(model_file=cfg["data"]["spm"])
    m = dict(cfg["model"]); name = m.pop("name")
    model = build_model(name, sp.get_piece_size(), **m).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, sp, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="experiments/<run-name>")
    # dev is excluded by default: it was used for checkpoint selection, not for reporting
    ap.add_argument("--sets", nargs="+", default=["test", "mafand_test", "flores_devtest"])
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=3000, help="smaller than training: beam multiplies the batch")
    ap.add_argument("--force", action="store_true", help="re-translate even if the file exists")
    ap.add_argument("--device")
    a = ap.parse_args()

    run_dir = Path(a.run)
    device = torch.device(a.device) if a.device else pick_device()
    model, sp, cfg = load_model(run_dir, device)
    out_dir = run_dir / "hyps"
    out_dir.mkdir(exist_ok=True)
    max_len = lambda s: int(cfg["eval"]["max_len_a"] * s + cfg["eval"]["max_len_b"])

    for name in a.sets:
        out = out_dir / f"{name}.txt"
        if out.exists() and not a.force:
            print(f"  {name}: exists, skipping")
            continue
        ds = TranslationDataset(EVAL_FILES[name], sp, max_src_len=256)   # never filtered, only a safety cap
        loader = DataLoader(ds, batch_sampler=TokenBatchSampler(ds, a.max_tokens, 64, shuffle=False),
                            collate_fn=collate)
        t0 = time.time()
        hyp_ids = translate(model, loader, device, max_len, method="beam", beam=a.beam)
        hyps = [sp.decode(h).replace("\n", " ") for h in hyp_ids]
        assert len(hyps) == len(ds), "lost sentences during translation"
        out.write_text("\n".join(hyps) + "\n", encoding="utf-8")
        print(f"  {name}: {len(hyps)} sentences in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
