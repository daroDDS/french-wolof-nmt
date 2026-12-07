"""
Blind human evaluation (single native-speaker rater).

Step 1 — build the sheet (after all three models have translated the test set):
    python scripts/human_eval.py make
  -> human_eval/rating_sheet.csv   open in Excel/Numbers, fill adequacy, fluency, comment
  -> human_eval/INSTRUCTIONS.md    the rating scales; read before starting
  -> human_eval/.key.json          which system produced each item. DO NOT OPEN before rating.

Step 2 — analyse (after rating):
    python scripts/human_eval.py analyze
  -> human_eval/results.json, printed summary

Design: 35 test sentences (17 bilalfaye + 18 galsenai, <= 40 French words), 3 systems
(LSTM, Transformer, mT5; 100% clean data, seed 13), shuffled, no system names, no reference.
5 items are repeated at random positions to measure the rater's self-consistency.
"""

import argparse
import csv
import json
import random
import re
import statistics
import sys
from itertools import combinations
from pathlib import Path

SYSTEMS = {
    "lstm": "experiments/lstm_clean100_s13/hyps/test.txt",
    "transformer": "experiments/transformer_clean100_s13/hyps/test.txt",
    "mt5": "results/mt5/mt5_clean100/hyps/test.txt",
}
PER_SOURCE = {"bilalfaye/english-wolof-french-translation": 17, "galsenai/french-wolof-translation": 18}
N_REPEATS, MAX_WORDS, SEED = 5, 40, 2026
OUT = Path("human_eval")

INSTRUCTIONS = """# Human evaluation: instructions

Rate every row. Judge the **Wolof translation against the French source**.
You do not see which system produced it, and there is no reference translation, on purpose.
Rate each row on its own; do not try to guess the system.

## Adequacy: is the meaning of the French sentence preserved?
5 = all the meaning is there
4 = most of the meaning; a small detail is missing or slightly wrong
3 = about half of the meaning
2 = only a small part of the meaning
1 = none of the meaning, or unrelated / empty output

## Fluency: is it natural Wolof, regardless of the French?
5 = natural, as a native speaker would say or write it
4 = good, with small awkwardness (word choice, spelling)
3 = understandable but clearly unnatural
2 = hard to understand
1 = not Wolof / incomprehensible

## Comment (optional, one short phrase)
Use it for the error analysis, e.g. "omission", "wrong word", "word order",
"repetition", "untranslated French", "hallucination", "name wrong", "spelling".

Code-switching with French words that Wolof speakers really use is NOT an error by itself.
Take breaks: about 110 rows. Do not change ratings after looking at the key.
"""


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_lines(path):
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def make():
    test = read_jsonl("data/final/test.jsonl")
    hyps = {}
    for name, path in SYSTEMS.items():
        if not Path(path).exists():
            sys.exit(f"Missing {path}. All three systems must have translated the test set first.")
        hyps[name] = read_lines(path)
        if len(hyps[name]) != len(test):
            sys.exit(f"{path} has {len(hyps[name])} lines, test set has {len(test)}")
    if (OUT / "rating_sheet.csv").exists():
        sys.exit("human_eval/rating_sheet.csv already exists. Delete it yourself if you really want a new sheet.")

    rng = random.Random(SEED)
    chosen = []
    for src, n in PER_SOURCE.items():
        pool = [i for i, r in enumerate(test) if r["source"] == src and len(r["fr"].split()) <= MAX_WORDS]
        chosen += rng.sample(pool, n)

    items = [{"sent": i, "system": s} for i in chosen for s in SYSTEMS]
    repeats = [dict(x, repeat_of=None) for x in rng.sample(items, N_REPEATS)]
    rng.shuffle(items)
    for r in repeats:                                      # insert repeats far from their original
        items.insert(rng.randrange(len(items) // 2, len(items) + 1), r)

    OUT.mkdir(exist_ok=True)
    key = []
    with open(OUT / "rating_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "french_source", "wolof_translation", "adequacy_1to5", "fluency_1to5", "comment"])
        for k, it in enumerate(items, 1):
            w.writerow([k, test[it["sent"]]["fr"], hyps[it["system"]][it["sent"]], "", "", ""])
            key.append({"item": k, "sent": it["sent"], "system": it["system"],
                        "source": test[it["sent"]]["source"], "is_repeat": "repeat_of" in it})
    (OUT / ".key.json").write_text(json.dumps(key, indent=1))
    (OUT / "INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"Wrote {len(items)} items to {OUT}/rating_sheet.csv ({len(chosen)} sentences x 3 systems "
          f"+ {N_REPEATS} repeats). Read {OUT}/INSTRUCTIONS.md first. Do not open {OUT}/.key.json.")


def wilcoxon(a, b):
    try:
        from scipy.stats import wilcoxon as w
    except ImportError:
        return None
    if all(x == y for x, y in zip(a, b)):
        return 1.0
    return float(w(a, b, zero_method="wilcox").pvalue)


def analyze():
    key = {k["item"]: k for k in json.loads((OUT / ".key.json").read_text())}
    ratings = {}
    with open(OUT / "rating_sheet.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                ratings[int(row["item"])] = (int(row["adequacy_1to5"]), int(row["fluency_1to5"]))
            except ValueError:
                sys.exit(f"Item {row['item']}: adequacy and fluency must be whole numbers 1-5.")
    if set(ratings) != set(key):
        sys.exit(f"{len(key) - len(ratings)} items are not rated yet.")
    if any(not 1 <= v <= 5 for r in ratings.values() for v in r):
        sys.exit("All ratings must be between 1 and 5.")

    main_items = [k for k in key.values() if not k["is_repeat"]]
    by = lambda sysname, src=None: [ratings[k["item"]] for k in main_items
                                    if k["system"] == sysname and (src is None or k["source"] == src)]
    res = {"n_sentences": len({k["sent"] for k in main_items}), "per_system": {}, "per_source": {},
           "wilcoxon_p": {}, "self_consistency": {}}
    for s in SYSTEMS:
        r = by(s)
        res["per_system"][s] = {"adequacy_mean": round(statistics.mean(x[0] for x in r), 2),
                                "fluency_mean": round(statistics.mean(x[1] for x in r), 2), "n": len(r)}
        for src in PER_SOURCE:
            rs = by(s, src)
            res["per_source"][f"{s} | {src.split('/')[0]}"] = {
                "adequacy_mean": round(statistics.mean(x[0] for x in rs), 2),
                "fluency_mean": round(statistics.mean(x[1] for x in rs), 2), "n": len(rs)}

    # Paired by sentence: same sentence, two systems
    def paired(s, dim):
        d = {k["sent"]: ratings[k["item"]][dim] for k in main_items if k["system"] == s}
        return [d[i] for i in sorted(d)]
    for a, b in combinations(SYSTEMS, 2):
        for dim, name in ((0, "adequacy"), (1, "fluency")):
            res["wilcoxon_p"][f"{a} vs {b} ({name})"] = wilcoxon(paired(a, dim), paired(b, dim))

    # Self-consistency: repeated item vs its first occurrence
    diffs = []
    for k in key.values():
        if k["is_repeat"]:
            orig = next(o for o in main_items if o["sent"] == k["sent"] and o["system"] == k["system"])
            diffs.append([abs(ratings[k["item"]][d] - ratings[orig["item"]][d]) for d in (0, 1)])
    res["self_consistency"] = {
        "n_repeats": len(diffs),
        "exact_agreement_adequacy": round(sum(d[0] == 0 for d in diffs) / len(diffs), 2),
        "exact_agreement_fluency": round(sum(d[1] == 0 for d in diffs) / len(diffs), 2),
        "mean_abs_diff_adequacy": round(statistics.mean(d[0] for d in diffs), 2),
        "mean_abs_diff_fluency": round(statistics.mean(d[1] for d in diffs), 2)}

    # Error analysis: group the rater's free-text comments by the words used,
    # plus an automatic check for repetition loops in the translation itself.
    groups = [
        ("wholly wrong", r"^\s*(wrong|incorrect)\s*\.?\s*$"),
        ("incomprehensible", r"incomprehensible|hard to understand"),
        ("part mistranslated", r"mistranslat|badly|part.{0,20}(wrong|not correct|mistranslat)|"
                               r"chang\w* the meaning|is wrong|not correct|incorrect"),
        ("missing content", r"missing|incomplete|only .{0,30}(translated|good|correct)"),
        ("name / number", r"\bname\b|\bdate\b|number (is|was) (wrong|not|incorrect)"),
        ("pronoun error", r"pronoun"),
        ("unnatural", r"natural"),
    ]
    loop_re = re.compile(r"(\b\w+\b)(?:[\s-]+\1\b){2,}")
    texts = {}
    with open(OUT / "rating_sheet.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts[int(row["item"])] = ((row.get("comment") or "").strip().lower(), row["wolof_translation"])
    names = [g for g, _ in groups] + ["repetition loop (automatic)"]
    err = {s: {g: 0 for g in names} for s in SYSTEMS}
    for k in main_items:
        comment, hyp = texts[k["item"]]
        matched = [g for g, rx in groups if comment and re.search(rx, comment)]
        if "wholly wrong" in matched:
            matched = ["wholly wrong"]
        for g in matched:
            err[k["system"]][g] += 1
        if loop_re.search(hyp):
            err[k["system"]]["repetition loop (automatic)"] += 1
    res["error_counts"] = err

    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if any(v is None for v in res["wilcoxon_p"].values()):
        print("Install scipy for the significance tests:  pip install scipy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "analyze"])
    {"make": make, "analyze": analyze}[ap.parse_args().step]()
