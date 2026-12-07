"""
Phase 2, Step 3 — Download the external test sets (never used for training).

    MAFAND-MT fr-wol test       (masakhane/mafand)               news domain, French original
    FLORES+ devtest fra/wol     (openlanguagedata/flores_plus)   wiki domain, GATED: accept terms + `hf auth login`

Writes to data/external/:
    mafand_test.jsonl, mafand_test.fr, mafand_test.wo
    flores_devtest.jsonl, flores_devtest.fr, flores_devtest.wo

The script DISCOVERS file paths in each repo instead of assuming them, and prints
what it found, so you can check the language direction yourself.

Usage:  python scripts/fetch_external.py
"""

import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

OUT = Path("data/external")
FR_KEYS = ("fr", "fra", "fra_Latn", "src")
WO_KEYS = ("wol", "wo", "wol_Latn", "tgt")


def pick(cols, candidates, what):
    for c in candidates:
        if c in cols:
            return c
    raise KeyError(f"Could not find the {what} column among {list(cols)}. Tell me what it prints.")


def save(pairs: pd.DataFrame, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = pairs[["fr", "wo"]].dropna()
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(pairs.itertuples(index=False)):
            f.write(json.dumps({"id": i, "source": name, "fr": r.fr, "wo": r.wo}, ensure_ascii=False) + "\n")
    for side in ("fr", "wo"):
        (OUT / f"{name}.{side}").write_text("\n".join(pairs[side]) + "\n", encoding="utf-8")
    print(f"  saved {len(pairs)} pairs -> {OUT}/{name}.*")
    print("  example:", json.dumps(pairs.iloc[0].to_dict(), ensure_ascii=False))


def find_files(repo, must_contain, revisions=("main", "refs/convert/parquet")):
    for rev in revisions:
        try:
            files = list_repo_files(repo, repo_type="dataset", revision=rev)
        except Exception as e:  # revision may not exist
            print(f"  [{repo}@{rev}] cannot list files: {type(e).__name__}: {e}")
            continue
        hits = [f for f in files if all(m.lower() in f.lower() for m in must_contain)]
        if hits:
            print(f"  [{repo}@{rev}] matching files: {hits}")
            return rev, hits
    return None, []


def mafand_to_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """MAFAND rows may be a nested `translation` dict or flat columns."""
    if "translation" in df.columns:
        df = pd.DataFrame(df["translation"].tolist())
    print("  MAFAND columns:", list(df.columns))
    return pd.DataFrame({"fr": df[pick(df.columns, FR_KEYS, "French")],
                         "wo": df[pick(df.columns, WO_KEYS, "Wolof")]})


def read_any(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        obj = json.loads(text)                     # whole file is one JSON value (array)
        return pd.DataFrame(obj if isinstance(obj, list) else [obj])
    except json.JSONDecodeError:                   # JSON Lines: one object per line
        return pd.DataFrame([json.loads(line) for line in text.splitlines() if line.strip()])


# A past commit of masakhane/mafand that still contains the parquet files.
MAFAND_PARQUET_COMMIT = "66d33290113e6af7daba1aa1f91309a99d7c02cc"
# Original data on GitHub (the URL the old loading script used).
MAFAND_GITHUB = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/fr-wol/test.json"


def fetch_mafand():
    print("MAFAND-MT fr-wol")
    # 1) Hugging Face: current main, then the known commit with parquet files
    rev, hits = find_files("masakhane/mafand", ["fr-wol", "test"], revisions=("main", MAFAND_PARQUET_COMMIT))
    if hits:
        path = hf_hub_download("masakhane/mafand", hits[0], repo_type="dataset", revision=rev)
        save(mafand_to_pairs(read_any(path)), "mafand_test")
        return
    # 2) GitHub fallback
    import urllib.request
    print(f"  trying GitHub: {MAFAND_GITHUB}")
    try:
        tmp = OUT / "_mafand_test_raw.json"
        OUT.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MAFAND_GITHUB, tmp)
        save(mafand_to_pairs(read_any(str(tmp))), "mafand_test")
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {e}. Send me this output.")


def flores_side(lang):
    rev, hits = find_files("openlanguagedata/flores_plus", ["devtest", lang], revisions=("main",))
    if not hits:
        raise FileNotFoundError(f"No devtest file for {lang}. Did you accept the terms and log in?")
    df = read_any(hf_hub_download("openlanguagedata/flores_plus", hits[0],
                                  repo_type="dataset", revision=rev))
    print(f"  {lang} columns:", list(df.columns), "rows:", len(df))
    return df


def fetch_flores():
    print("FLORES+ devtest fra_Latn / wol_Latn")
    try:
        fr, wo = flores_side("fra_Latn"), flores_side("wol_Latn")
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {e}")
        return
    if "id" in fr.columns and "id" in wo.columns:      # align on sentence id, not on row order
        m = fr[["id", "text"]].merge(wo[["id", "text"]], on="id", suffixes=("_fr", "_wo"))
    else:
        assert len(fr) == len(wo), "different lengths and no id column: cannot align safely"
        m = pd.DataFrame({"text_fr": fr["text"].values, "text_wo": wo["text"].values})
    save(m.rename(columns={"text_fr": "fr", "text_wo": "wo"}), "flores_devtest")


if __name__ == "__main__":
    fetch_mafand()
    fetch_flores()
