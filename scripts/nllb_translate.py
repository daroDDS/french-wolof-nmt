"""
Zero-shot reference: translate the evaluation sets with NLLB-200 (no training).

NLLB-200 was trained on Wolof (wol_Latn), unlike mT5. It is a REFERENCE POINT, not a
fourth system in the comparison: it is larger and saw far more data, and its training
data may overlap with our test sets (FLORES was created by the NLLB team).

Kaggle usage (one GPU is enough):
    !pip install -q sacrebleu
    !python $(find /kaggle/input -name nllb_translate.py | head -1) --data-dir /kaggle/input

Writes /kaggle/working/nllb_zeroshot/hyps/{test,mafand_test,flores_devtest}.txt + summary.json
-> download into results/nllb/nllb_zeroshot/ on your Mac; scripts/score.py finds it there.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

SETS = ["test", "mafand_test", "flores_devtest"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def find(data_dir: Path, name: str) -> Path:
    hits = sorted(data_dir.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {data_dir}")
    return hits[0]


@torch.no_grad()
def translate(model, tok, sources, batch_size, beams, device):
    tgt_id = tok.convert_tokens_to_ids("wol_Latn")
    if tgt_id == tok.unk_token_id:
        raise ValueError("wol_Latn is not a known language code for this tokenizer")
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    out = [None] * len(sources)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tok([sources[i] for i in idx], return_tensors="pt", padding=True,
                    truncation=True, max_length=256).to(device)
        gen = model.generate(**batch, forced_bos_token_id=tgt_id, num_beams=beams,
                             max_new_tokens=int(1.5 * batch["input_ids"].shape[1] + 10))
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text.strip().replace("\n", " ")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--run-name", default="nllb_zeroshot")
    ap.add_argument("--model-name", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--fp32", action="store_true", help="default is fp16 on GPU (inference only)")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" and not a.fp32 else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model_name, src_lang="fra_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_name, torch_dtype=dtype).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} dtype={dtype} params={n_params:,}")

    run_dir = Path(a.out_dir) / a.run_name
    (run_dir / "hyps").mkdir(parents=True, exist_ok=True)
    timings = {}
    for name in SETS:
        rows = read_jsonl(find(Path(a.data_dir), f"{name}.jsonl"))
        t0 = time.time()
        hyps = translate(model, tok, [r["fr"] for r in rows], a.batch, a.beams, device)
        assert len(hyps) == len(rows)
        (run_dir / "hyps" / f"{name}.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        timings[name] = round(time.time() - t0, 1)
        print(f"  {name}: {len(hyps)} sentences in {timings[name]}s")
        print(f"    FR: {rows[0]['fr']}\n    WO: {hyps[0]}")

    summary = {"model": a.model_name, "params_total": n_params, "dtype": str(dtype), "beams": a.beams,
               "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
               "translate_seconds": timings}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
