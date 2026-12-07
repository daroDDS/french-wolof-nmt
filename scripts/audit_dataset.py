"""
Phase 2, Step 1 — Dataset audit for galsenai/centralized_wolof_french_translation_data.

Goal: verify the reported statistics and surface data-quality problems BEFORE
we clean, split, or train anything. This script only *reads* and *reports*;
it never modifies the data.

Usage:
    python scripts/audit_dataset.py --out reports/audit

Outputs (in --out):
    audit_report.json        all numeric findings
    samples_random.csv       30 random pairs per source (for your manual reading)
    samples_len_ratio.csv    most extreme length-ratio pairs (likely misalignment)
    samples_dup_fr.csv       French sentences that appear with >1 different Wolof translation
    samples_suspect_lang.csv Wolof side that looks like French (untranslated / wrong column)
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

DATASET_ID = "galsenai/centralized_wolof_french_translation_data"
EXPECTED_COLS = {"wo", "fr", "source"}
SEED = 13

# Characters typical of standard (CLAD) Wolof orthography. Their absence across
# a whole source is a hint of non-standard / French-influenced spelling.
WOLOF_CHARS = set("ëéàóñŋ")
# Very frequent French function words. A Wolof sentence dominated by these is
# probably French that was never translated, or a column swap.
FR_STOPWORDS = {
    "le", "la", "les", "des", "est", "et", "une", "un", "du", "dans", "que",
    "qui", "pour", "pas", "ce", "il", "elle", "nous", "vous", "sont", "avec",
}


def norm(text: str) -> str:
    """Normalisation used ONLY for duplicate detection (not for training)."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def fr_stopword_ratio(text: str) -> float:
    toks = re.findall(r"\w+", text.lower())
    if not toks:
        return 0.0
    return sum(t in FR_STOPWORDS for t in toks) / len(toks)


def describe(series: pd.Series) -> dict:
    q = series.quantile([0.01, 0.05, 0.5, 0.95, 0.99]).round(2).to_dict()
    return {
        "mean": round(float(series.mean()), 2),
        "min": float(series.min()),
        "max": float(series.max()),
        **{f"p{int(k * 100)}": v for k, v in q.items()},
    }


def audit(df: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # 1. Schema -------------------------------------------------------------
    missing_cols = EXPECTED_COLS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Unexpected schema. Missing columns: {missing_cols}. Found: {list(df.columns)}")
    report["n_rows"] = len(df)
    report["columns"] = list(df.columns)
    report["rows_per_source"] = df["source"].value_counts(dropna=False).to_dict()

    # 2. Missing / empty ----------------------------------------------------
    for col in ("wo", "fr"):
        is_null = df[col].isna()
        is_blank = df[col].fillna("").str.strip().eq("")
        report[f"{col}_null"] = int(is_null.sum())
        report[f"{col}_blank_or_null"] = int(is_blank.sum())
    valid = df.dropna(subset=["wo", "fr"]).copy()
    valid = valid[valid["wo"].str.strip().ne("") & valid["fr"].str.strip().ne("")]
    report["n_valid_nonempty"] = len(valid)

    valid["wo_n"] = valid["wo"].map(norm)
    valid["fr_n"] = valid["fr"].map(norm)

    # 3. Duplicates ---------------------------------------------------------
    report["exact_dup_pairs"] = int(valid.duplicated(subset=["wo", "fr"]).sum())
    report["normalized_dup_pairs"] = int(valid.duplicated(subset=["wo_n", "fr_n"]).sum())
    report["dup_fr_only"] = int(valid.duplicated(subset=["fr_n"]).sum())
    report["dup_wo_only"] = int(valid.duplicated(subset=["wo_n"]).sum())
    report["unique_pairs_after_norm_dedup"] = int(len(valid) - report["normalized_dup_pairs"])
    report["unique_fr_sentences"] = int(valid["fr_n"].nunique())  # basis for grouped splits

    # Pairs present in BOTH sources (cross-source overlap = aggregation artefact)
    per_pair_sources = valid.groupby(["wo_n", "fr_n"])["source"].nunique()
    report["pairs_in_multiple_sources"] = int((per_pair_sources > 1).sum())

    # Same French sentence, different Wolof translations
    multi = valid.groupby("fr_n")["wo_n"].nunique()
    multi_fr = multi[multi > 1].index
    report["fr_with_multiple_wo"] = int(len(multi_fr))
    (valid[valid["fr_n"].isin(multi_fr)]
        .sort_values("fr_n")[["source", "fr", "wo"]]
        .head(200).to_csv(out / "samples_dup_fr.csv", index=False))

    # 4. Copies and wrong-language signals ----------------------------------
    report["wo_equals_fr"] = int((valid["wo_n"] == valid["fr_n"]).sum())
    valid["wo_fr_stop"] = valid["wo"].map(fr_stopword_ratio)
    suspect = valid[valid["wo_fr_stop"] > 0.25]
    report["wo_looks_french_(stopword_ratio>0.25)"] = int(len(suspect))
    (suspect.sort_values("wo_fr_stop", ascending=False)[["source", "fr", "wo", "wo_fr_stop"]]
        .head(200).to_csv(out / "samples_suspect_lang.csv", index=False))

    # 5. Lengths and length ratio -------------------------------------------
    valid["wo_chars"] = valid["wo"].str.len()
    valid["fr_chars"] = valid["fr"].str.len()
    valid["wo_words"] = valid["wo"].str.split().str.len()
    valid["fr_words"] = valid["fr"].str.split().str.len()
    valid["ratio"] = (valid["wo_chars"] / valid["fr_chars"]).round(3)

    report["length_stats"] = {}
    for src, g in valid.groupby("source"):
        report["length_stats"][src] = {
            "wo_words": describe(g["wo_words"]),
            "fr_words": describe(g["fr_words"]),
            "wo/fr_char_ratio": describe(g["ratio"]),
        }
    report["ratio_outliers_(<0.33_or_>3)"] = int(((valid["ratio"] < 0.33) | (valid["ratio"] > 3)).sum())
    report["wo_over_100_words"] = int((valid["wo_words"] > 100).sum())
    report["fr_over_100_words"] = int((valid["fr_words"] > 100).sum())

    extremes = pd.concat([valid.nsmallest(50, "ratio"), valid.nlargest(50, "ratio")])
    extremes[["source", "ratio", "fr", "wo"]].to_csv(out / "samples_len_ratio.csv", index=False)

    # 6. Orthography signal per source --------------------------------------
    has_wolof_char = valid["wo"].map(lambda s: any(c in WOLOF_CHARS for c in s.lower()))
    report["pct_wo_with_wolof_diacritics_by_source"] = (
        has_wolof_char.groupby(valid["source"]).mean().mul(100).round(1).to_dict()
    )

    # 7. Random samples for manual reading ----------------------------------
    # (explicit loop: groupby.apply drops the group column in recent pandas)
    samples = [g.sample(min(30, len(g)), random_state=SEED) for _, g in valid.groupby("source")]
    pd.concat(samples)[["source", "fr", "wo"]].to_csv(out / "samples_random.csv", index=False)

    with open(out / "audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/audit")
    args = parser.parse_args()

    from datasets import load_dataset  # imported here so audit() is testable offline
    ds = load_dataset(DATASET_ID)
    print(ds)  # shows splits and sizes as delivered by the Hub
    if len(ds) != 1:
        print(f"NOTE: expected a single split, found {list(ds.keys())}. Auditing their concatenation.")
    df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)

    report = audit(df, Path(args.out))
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
