"""
Are MAFAND and FLORES really "out-of-domain" for our models?

We already removed the MAFAND *test* and FLORES *devtest* sentences from training.
This checks the OTHER parts of those datasets (MAFAND train/dev, FLORES dev):
if they are in our training data, our models trained on the same sources,
domain and translators as the external test sets. That is not test leakage,
but it changes how the external results should be interpreted.

Usage (needs internet; FLORES+ is gated, so stay logged in with `hf auth login`):
    python scripts/check_external_family.py
"""

import json
import re
import unicodedata
import urllib.request
from pathlib import Path

MAFAND_URL = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/fr-wol/{split}.json"
TRAIN = "data/final/train_clean_100.jsonl"


def norm(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(t))).strip().lower()


def read_any_json(text):
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def mafand(split):
    rows = read_any_json(urllib.request.urlopen(MAFAND_URL.format(split=split)).read().decode("utf-8"))
    rows = [r.get("translation", r) for r in rows]
    return [(r["fr"], r["wol"]) for r in rows]


def flores_dev():
    from huggingface_hub import hf_hub_download
    side = {}
    for lang in ("fra_Latn", "wol_Latn"):
        path = hf_hub_download("openlanguagedata/flores_plus", f"dev/{lang}.jsonl", repo_type="dataset")
        side[lang] = {r["id"]: r["text"] for r in read_any_json(Path(path).read_text(encoding="utf-8"))}
    return [(side["fra_Latn"][i], side["wol_Latn"][i]) for i in side["fra_Latn"] if i in side["wol_Latn"]]


def main():
    train = [json.loads(l) for l in open(TRAIN, encoding="utf-8")]
    tr_fr = {norm(r["fr"]) for r in train}
    tr_wo = {norm(r["wo"]) for r in train}
    by_src = {}
    for r in train:
        by_src.setdefault(norm(r["fr"]), r["source"])

    sets = {}
    for split in ("train", "dev"):
        try:
            sets[f"MAFAND {split}"] = mafand(split)
        except Exception as e:
            print(f"MAFAND {split}: could not download ({type(e).__name__}: {e})")
    try:
        sets["FLORES dev"] = flores_dev()
    except Exception as e:
        print(f"FLORES dev: could not download ({type(e).__name__}: {e})")

    print(f"\nTraining set: {len(train)} pairs ({TRAIN})\n")
    print(f"{'set':12} {'size':>6} {'FR in train':>14} {'WO in train':>14}  sources of matches")
    for name, pairs in sets.items():
        fr_hit = [p for p in pairs if norm(p[0]) in tr_fr]
        wo_hit = [p for p in pairs if norm(p[1]) in tr_wo]
        srcs = {}
        for p in fr_hit:
            s = by_src.get(norm(p[0]), "?").split("/")[0]
            srcs[s] = srcs.get(s, 0) + 1
        pct = lambda k: f"{len(k):5} ({100 * len(k) / max(1, len(pairs)):4.1f}%)"
        print(f"{name:12} {len(pairs):6} {pct(fr_hit):>14} {pct(wo_hit):>14}  {srcs}")


if __name__ == "__main__":
    main()
