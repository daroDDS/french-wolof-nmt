"""
Phase 2, Step 2 — Cleaning and leakage-free splitting.

Reads the raw GalsenAI corpus, labels every row with the FIRST cleaning rule it
fails (or keeps it), then builds:

    data/processed/dev.jsonl, test.jsonl           (from CLEAN data, grouped by French sentence)
    data/processed/train_clean_{25,50,100}.jsonl   (nested, stratified by source)
    data/processed/train_raw_100.jsonl             (only empty rows removed)
    data/processed/train_raw_matched.jsonl         (raw, same per-source size as train_clean_100)

and reports in reports/cleaning/.

Text is NEVER modified. Normalisation (norm) is used only to compare sentences.

Usage:
    python scripts/clean_and_split.py
    python scripts/clean_and_split.py --external-files data/external/mafand_test.fr data/external/flores_devtest.fr ...
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_ID = "galsenai/centralized_wolof_french_translation_data"
SEED = 13
FRACTIONS = (0.25, 0.50, 1.00)

# Fixed held-out sizes per source (rows). Not proportional on purpose: we want
# enough sentences per source for a reliable per-source score.
TEST_SIZE = {
    "bilalfaye/english-wolof-french-translation": 2000,
    "galsenai/french-wolof-translation": 1000,
    "UNKNOWN": 300,
}
DEV_SIZE = {k: v // 2 for k, v in TEST_SIZE.items()}

WOLOF_CHARS = set("ëéàóñŋ")
# Stricter than the audit list: "la" and "du" removed, they are common Wolof words.
FR_STOPWORDS = {
    "le", "les", "des", "est", "et", "une", "un", "dans", "que", "qui",
    "pour", "pas", "ce", "il", "elle", "nous", "vous", "sont", "avec",
}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip().lower()


def fr_stopword_ratio(text: str) -> float:
    toks = re.findall(r"\w+", str(text).lower())
    return sum(t in FR_STOPWORDS for t in toks) / len(toks) if toks else 0.0


# --------------------------------------------------------------------------- cleaning
def label_rows(df: pd.DataFrame, a) -> pd.DataFrame:
    """Add features and a `drop_reason` column (None = keep). First failing rule wins."""
    df = df.copy()
    df["source"] = df["source"].fillna("UNKNOWN")
    df["wo"] = df["wo"].fillna("")
    df["fr"] = df["fr"].fillna("")
    df["wo_n"] = df["wo"].map(norm)
    df["fr_n"] = df["fr"].map(norm)
    df["wo_words"] = df["wo"].str.split().str.len()
    df["fr_words"] = df["fr"].str.split().str.len()
    df["ratio"] = df["wo"].str.len() / df["fr"].str.len().replace(0, np.nan)
    df["wo_fr_stop"] = df["wo"].map(fr_stopword_ratio)
    df["wo_has_wolof_char"] = df["wo"].map(lambda s: any(c in WOLOF_CHARS for c in s.lower()))

    rules = [
        ("empty", (df["wo_n"] == "") | (df["fr_n"] == "")),
        ("wo_equals_fr", df["wo_n"] == df["fr_n"]),
        ("length_ratio", (df["ratio"] < a.ratio_lo) | (df["ratio"] > a.ratio_hi)),
        ("too_long", (df["wo_words"] > a.max_words) | (df["fr_words"] > a.max_words)),
        ("untranslated", (df["wo_fr_stop"] > a.fr_stop) & ~df["wo_has_wolof_char"]),
    ]
    df["drop_reason"] = None
    for name, mask in rules:
        df.loc[mask & df["drop_reason"].isna(), "drop_reason"] = name
    # duplicates are judged only among rows that survived the rules above
    alive = df["drop_reason"].isna()
    dup = df[alive].duplicated(subset=["wo_n", "fr_n"], keep="first")
    df.loc[dup[dup].index, "drop_reason"] = "duplicate"
    return df


# --------------------------------------------------------------------------- splitting
def heldout_split(clean: pd.DataFrame, rng: np.random.Generator):
    """Pick dev/test from clean data. Whole French-sentence groups move together."""
    groups = clean.groupby("fr_n", sort=False)
    gsrc = groups["source"].first()            # stratum of each group
    gsize = groups.size()
    test_keys, dev_keys = [], []
    for src in gsrc.unique():
        if src not in TEST_SIZE:
            raise KeyError(f"No held-out size defined for source {src!r}. Add it to TEST_SIZE.")
        keys = gsrc[gsrc == src].index.to_numpy()
        keys = keys[rng.permutation(len(keys))]
        n_test = n_dev = 0
        for k in keys:
            if n_test < TEST_SIZE[src]:
                test_keys.append(k); n_test += gsize[k]
            elif n_dev < DEV_SIZE[src]:
                dev_keys.append(k); n_dev += gsize[k]
            else:
                break
    test = clean[clean["fr_n"].isin(set(test_keys))]
    dev = clean[clean["fr_n"].isin(set(dev_keys))]
    return dev, test


def remove_leakage(train: pd.DataFrame, blocked_fr: set, blocked_wo: set) -> pd.DataFrame:
    leak = train["fr_n"].isin(blocked_fr) | train["wo_n"].isin(blocked_wo)
    return train[~leak]


def nested_subsets(train: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Shuffle once within each source; a fraction f takes the first ceil(f*n) rows.
    Smaller subsets are therefore always contained in larger ones."""
    train = train.copy()
    train["_rank"] = 0
    for src, idx in train.groupby("source").groups.items():
        train.loc[idx, "_rank"] = rng.permutation(len(idx))
    sizes = train.groupby("source").size()
    out = {}
    for f in FRACTIONS:
        keep = train["_rank"] < np.ceil(f * train["source"].map(sizes))
        out[f] = train[keep].drop(columns="_rank")
    return out


def matched_sample(raw: pd.DataFrame, target: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Random raw rows with the same per-source counts as `target`."""
    parts = []
    for src, n in target.groupby("source").size().items():
        pool = raw[raw["source"] == src]
        parts.append(pool.sample(n=n, random_state=int(rng.integers(1e9))))
    return pd.concat(parts)


def load_external(paths) -> dict:
    """Return {file path: set of normalised sentences}."""
    by_file = {}
    for p in paths or []:
        with open(p, encoding="utf-8") as f:
            by_file[str(p)] = {norm(line) for line in f if line.strip()}
    return by_file


def write_jsonl(df: pd.DataFrame, path: Path):
    cols = ["id", "source", "fr", "wo"]
    with open(path, "w", encoding="utf-8") as f:
        for rec in df[cols].to_dict("records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def counts(df: pd.DataFrame) -> dict:
    return {"total": len(df), **df["source"].value_counts().to_dict()}


# --------------------------------------------------------------------------- main
def run(df_raw: pd.DataFrame, a) -> dict:
    data_dir, rep_dir = Path(a.data_out), Path(a.report_out)
    data_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = df_raw.reset_index(drop=True)
    df.insert(0, "id", df.index)            # traceable back to the original row
    df = label_rows(df, a)

    # Reports on what each rule removed
    report = {"params": vars(a), "rows_raw": counts(df)}
    report["dropped_by_rule"] = (
        df[df["drop_reason"].notna()].groupby(["drop_reason", "source"]).size()
        .unstack(fill_value=0).to_dict(orient="index"))
    for reason, g in df[df["drop_reason"].notna()].groupby("drop_reason"):
        g[["id", "source", "ratio", "fr", "wo"]].sample(min(100, len(g)), random_state=SEED) \
            .to_csv(rep_dir / f"dropped_{reason}.csv", index=False)
    # Borderline rows kept/dropped near the ratio thresholds, for manual checking
    near = df[df["drop_reason"].isna() | (df["drop_reason"] == "length_ratio")]
    lo = near[near["ratio"].between(a.ratio_lo - 0.08, a.ratio_lo + 0.07)]
    hi = near[near["ratio"].between(a.ratio_hi - 0.5, a.ratio_hi + 0.5)]
    pd.concat([lo.sample(min(25, len(lo)), random_state=SEED),
               hi.sample(min(25, len(hi)), random_state=SEED)]) \
        [["id", "source", "ratio", "drop_reason", "fr", "wo"]] \
        .sort_values("ratio").to_csv(rep_dir / "borderline_ratio.csv", index=False)

    clean = df[df["drop_reason"].isna()]
    raw = df[df["drop_reason"] != "empty"]   # 'raw' = everything trainable

    # External test sets: measure overlap with the corpus, then exclude those
    # rows BEFORE choosing dev/test, so all test sets are disjoint.
    ext_by_file = load_external(a.external_files)
    external = set().union(*ext_by_file.values()) if ext_by_file else set()
    report["external_sentences_loaded"] = len(external)
    if not external:
        print("WARNING: no external test files given. MAFAND/FLORES overlap NOT removed yet.")
    report["external_overlap_rows_by_file"] = {}
    for path, sents in ext_by_file.items():
        col = "wo_n" if path.endswith((".wo", ".wol")) else "fr_n"
        hit = df[col].isin(sents)
        report["external_overlap_rows_by_file"][path] = {
            "rows_matching": int(hit.sum()),
            "distinct_external_sentences_found": int(df.loc[hit, col].nunique()),
            "external_sentences_total": len(sents),
            "by_source": df.loc[hit, "source"].value_counts().to_dict(),
        }
    in_external = clean["fr_n"].isin(external) | clean["wo_n"].isin(external)
    pool = clean[~in_external]

    # Held-out sets and leakage blocking
    dev, test = heldout_split(pool, rng)
    blocked_fr = set(dev["fr_n"]) | set(test["fr_n"])
    blocked_wo = set(dev["wo_n"]) | set(test["wo_n"])

    def block(frame):
        before = len(frame)
        frame = remove_leakage(frame, blocked_fr | external, blocked_wo | external)
        return frame, before - len(frame)

    train_clean, leak_c = block(clean[~clean["id"].isin(set(dev["id"]) | set(test["id"]))])
    train_raw, leak_r = block(raw[~raw["id"].isin(set(dev["id"]) | set(test["id"]))])
    report["leakage_rows_removed"] = {"train_clean": leak_c, "train_raw": leak_r}

    subsets = nested_subsets(train_clean, rng)
    raw_matched = matched_sample(train_raw, subsets[1.0], rng)

    # Sanity checks: fail loudly rather than silently produce a bad split
    for name, tr in [("clean_100", subsets[1.0]), ("raw_100", train_raw), ("raw_matched", raw_matched)]:
        assert not (set(tr["fr_n"]) & blocked_fr), f"French leakage in {name}"
        assert not (set(tr["wo_n"]) & blocked_wo), f"Wolof leakage in {name}"
    assert set(subsets[0.25]["id"]) <= set(subsets[0.5]["id"]) <= set(subsets[1.0]["id"]), "subsets not nested"
    assert not (set(dev["fr_n"]) & set(test["fr_n"])), "dev/test overlap"
    for name, h in [("dev", dev), ("test", test)]:
        assert not ((set(h["fr_n"]) | set(h["wo_n"])) & external), f"{name} overlaps an external test set"

    outputs = {"dev": dev, "test": test, "train_raw_100": train_raw, "train_raw_matched": raw_matched,
               **{f"train_clean_{int(f * 100)}": s for f, s in subsets.items()}}
    report["splits"] = {}
    for name, frame in outputs.items():
        write_jsonl(frame, data_dir / f"{name}.jsonl")
        report["splits"][name] = counts(frame)

    if len(subsets[1.0]) < 50_000:
        print(f"WARNING: train_clean_100 has {len(subsets[1.0])} rows (< 50,000 course requirement).")

    with open(rep_dir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ratio-lo", type=float, default=0.33)
    p.add_argument("--ratio-hi", type=float, default=3.0)
    p.add_argument("--max-words", type=int, default=100)
    p.add_argument("--fr-stop", type=float, default=0.4)
    p.add_argument("--external-files", nargs="*", default=[],
                   help="Plain-text files (one sentence per line) of external test sets, FR and WO sides.")
    p.add_argument("--data-out", default="data/processed")
    p.add_argument("--report-out", default="reports/cleaning")
    return p.parse_args(argv)


def main():
    a = parse_args()
    from datasets import load_dataset
    ds = load_dataset(DATASET_ID)
    df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)
    report = run(df, a)
    print(json.dumps({k: report[k] for k in
                      ["rows_raw", "dropped_by_rule", "external_overlap_rows_by_file",
                       "leakage_rows_removed", "splits"]},
                     ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
