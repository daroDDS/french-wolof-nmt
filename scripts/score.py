"""
Score all models with the same code.

Reads translations from:
    experiments/<model>_<data>_s<seed>/hyps/<set>.txt      (LSTM, Transformer)
    results/mt5/mt5_<data>/hyps/<set>.txt                  (mT5, downloaded from Kaggle)
Run names must look like lstm_clean100_s13, transformer_rawmatched_s21, mt5_clean25.
Pilot/debug runs (no seed in the name) are ignored, except mT5 (seed 13).

Writes to results/:
    scores_runs.csv        one row per run x eval set (x source for the in-corpus test set)
    scores_summary.csv     mean / std over seeds
    significance.csv       paired bootstrap tests between models
    training_cost.csv      parameters, epochs, training hours, hardware
    signatures.txt         sacreBLEU metric signatures (for the report)

Usage:  python scripts/score.py
"""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF

REF_FILES = {
    "dev": "data/final/dev.jsonl",
    "test": "data/final/test.jsonl",
    "mafand_test": "data/external/mafand_test.jsonl",
    "flores_devtest": "data/external/flores_devtest.jsonl",
}
NAME_RE = re.compile(r"^(lstm|transformer|mt5)_(clean25|clean50|clean100|raw100|rawmatched)(?:_s(\d+))?$")
REFERENCE_RUNS = {"nllb_zeroshot": ("nllb", "zeroshot")}   # inference-only reference systems
OUT = Path("results")
N_BOOT, BOOT_SEED = 1000, 12345


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_hyps(path):
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def find_runs():
    runs = []
    candidates = (list(Path("experiments").glob("*/hyps")) + list(Path("results/mt5").glob("*/hyps"))
                  + list(Path("results/nllb").glob("*/hyps")))
    for hyp_dir in candidates:
        if hyp_dir.parent.name in REFERENCE_RUNS:
            model, data = REFERENCE_RUNS[hyp_dir.parent.name]
            runs.append({"run": hyp_dir.parent.name, "model": model, "data": data, "seed": 0, "dir": hyp_dir.parent})
            continue
        m = NAME_RE.match(hyp_dir.parent.name)
        if not m:
            continue
        model, data, seed = m.group(1), m.group(2), m.group(3)
        if seed is None and model != "mt5":
            continue                                   # pilot run without a seed
        runs.append({"run": hyp_dir.parent.name, "model": model, "data": data,
                     "seed": int(seed) if seed else 13, "dir": hyp_dir.parent})
    return sorted(runs, key=lambda r: (r["model"], r["data"], r["seed"]))


# ----------------------------------------------------------------------------- metrics
CHRF_PP = CHRF(word_order=2)          # chrF++
BLEU_M = BLEU()


# Same word 3+ times in a row. Wolof uses natural reduplication (2x, e.g. "ndank ndank"),
# so 2x is never counted; 3x is not natural Wolof (judged by a native speaker).
LOOP_RE = re.compile(r"(\b\w+\b)(?:[\s-]+\1\b){2,}")


def repeat_pct(hyps):
    """Share of output sentences with a degenerate repetition loop (error analysis)."""
    return 100 * sum(bool(LOOP_RE.search(h)) for h in hyps) / max(1, len(hyps))


def corpus_scores(hyps, refs):
    return {"chrf": CHRF_PP.corpus_score(hyps, [refs]).score,
            "bleu": BLEU_M.corpus_score(hyps, [refs]).score,
            "repeat_pct": repeat_pct(hyps)}


def sentence_stats(metric, hyps, refs):
    """Per-sentence sufficient statistics: corpus score of any subset = score of summed stats.
    This is how sacreBLEU's own paired bootstrap works, and makes 1000 resamples fast."""
    return np.array(metric._extract_corpus_statistics(hyps, [refs]))


def score_from_stats(metric, stats_sum):
    return metric._compute_score_from_stats(list(stats_sum)).score


def paired_bootstrap(hyps_a, hyps_b, refs, metric=CHRF_PP):
    """H0: system B is not better than A. p = share of resamples where B <= A."""
    sa, sb = sentence_stats(metric, hyps_a, refs), sentence_stats(metric, hyps_b, refs)
    rng = np.random.default_rng(BOOT_SEED)
    n = len(refs)
    deltas = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        deltas.append(score_from_stats(metric, sb[idx].sum(0)) - score_from_stats(metric, sa[idx].sum(0)))
    deltas = np.array(deltas)
    observed = score_from_stats(metric, sb.sum(0)) - score_from_stats(metric, sa.sum(0))
    return {"delta": float(observed), "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)), "p_value": float((deltas <= 0).mean())}


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    refs = {name: read_jsonl(path) for name, path in REF_FILES.items() if Path(path).exists()}
    runs = find_runs()
    if not runs:
        raise SystemExit("No runs with translations found. Run scripts/translate_all.sh first.")
    print(f"Found {len(runs)} runs with translations.")

    rows, hyp_cache = [], {}
    for r in runs:
        for set_name, ref_rows in refs.items():
            path = r["dir"] / "hyps" / f"{set_name}.txt"
            if not path.exists():
                continue
            hyps = read_hyps(path)
            if len(hyps) != len(ref_rows):
                raise ValueError(f"{path}: {len(hyps)} lines but {len(ref_rows)} references")
            hyp_cache[(r["run"], set_name)] = hyps
            ref_text = [x["wo"] for x in ref_rows]
            base = {k: r[k] for k in ("run", "model", "data", "seed")}
            rows.append({**base, "set": set_name, "source": "ALL", "n": len(hyps),
                         **corpus_scores(hyps, ref_text)})
            if set_name == "test":                      # per-source scores + macro average
                per_src = []
                for src in sorted({x["source"] for x in ref_rows}):
                    idx = [i for i, x in enumerate(ref_rows) if x["source"] == src]
                    s = corpus_scores([hyps[i] for i in idx], [ref_text[i] for i in idx])
                    per_src.append(s)
                    rows.append({**base, "set": "test", "source": src, "n": len(idx), **s})
                rows.append({**base, "set": "test", "source": "MACRO_AVG", "n": len(hyps),
                             "chrf": statistics.mean(s["chrf"] for s in per_src),
                             "bleu": statistics.mean(s["bleu"] for s in per_src),
                             "repeat_pct": statistics.mean(s["repeat_pct"] for s in per_src)})

    fields = ["run", "model", "data", "seed", "set", "source", "n", "chrf", "bleu", "repeat_pct"]
    with open(OUT / "scores_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        w.writerows({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()} for row in rows)

    # Mean / std over seeds
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["data"], row["set"], row["source"])].append(row)
    summary = []
    for (model, data, set_name, src), g in sorted(groups.items()):
        rec = {"model": model, "data": data, "set": set_name, "source": src, "n_seeds": len(g)}
        for m in ("chrf", "bleu", "repeat_pct"):
            vals = [x[m] for x in g]
            rec[f"{m}_mean"] = round(statistics.mean(vals), 2)
            rec[f"{m}_std"] = round(statistics.stdev(vals), 2) if len(vals) > 1 else ""
        summary.append(rec)
    with open(OUT / "scores_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

    # Paired bootstrap, run for EVERY seed pair.
    # One bootstrap only measures test-set sampling uncertainty; seed-to-seed training
    # variance can be larger. So we pair runs with the same seed (13-13, 21-21, 42-42);
    # a model with a single run (mT5) is paired with each seed of the other model.
    # A difference is robust only if it is significant, in the same direction, for all pairs.
    runs_of = defaultdict(dict)                          # (model, data) -> {seed: run}
    for r in runs:
        runs_of[(r["model"], r["data"])][r["seed"]] = r["run"]

    def seed_pairs(key_a, key_b):
        sa, sb = runs_of.get(key_a, {}), runs_of.get(key_b, {})
        if not sa or not sb:
            return []
        if len(sa) == 1 or len(sb) == 1:                 # single-run model vs every seed of the other
            return [(ra, rb, f"{a_seed}-{b_seed}") for a_seed, ra in sa.items() for b_seed, rb in sb.items()]
        return [(sa[x], sb[x], f"{x}-{x}") for x in sorted(set(sa) & set(sb))]

    comparisons = [((a, d), (b, d), f"{b} vs {a}", d)
                   for a, b in [("lstm", "transformer"), ("lstm", "mt5"), ("transformer", "mt5")]
                   for d in ("clean25", "clean50", "clean100")]
    comparisons += [(("transformer", base), ("transformer", "clean100"), f"clean100 vs {base}", "transformer")
                    for base in ("raw100", "rawmatched")]
    sig, sig_summary = [], []
    for set_name, ref_rows in refs.items():
        if set_name == "dev":
            continue                                     # dev was used for model selection
        ref_text = [x["wo"] for x in ref_rows]
        for key_a, key_b, label, data in comparisons:
            results = []
            for ra, rb, seeds in seed_pairs(key_a, key_b):
                if (ra, set_name) in hyp_cache and (rb, set_name) in hyp_cache:
                    res = paired_bootstrap(hyp_cache[(ra, set_name)], hyp_cache[(rb, set_name)], ref_text)
                    sig.append({"set": set_name, "comparison": label, "data": data, "seeds": seeds, **res})
                    results.append(res)
            if results:
                better = sum(r["p_value"] < 0.05 for r in results)            # B significantly better
                worse = sum(r["p_value"] > 0.95 for r in results)             # B significantly worse
                sig_summary.append({
                    "set": set_name, "comparison": label, "data": data, "n_pairs": len(results),
                    "mean_delta": round(statistics.mean(r["delta"] for r in results), 2),
                    "sig_better": better, "sig_worse": worse,
                    "verdict": ("B better (all pairs)" if better == len(results) else
                                "B worse (all pairs)" if worse == len(results) else "inconsistent / no robust difference")})
    if sig:
        with open(OUT / "significance.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sig[0])); w.writeheader()
            w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()} for s in sig)
        with open(OUT / "significance_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sig_summary[0])); w.writeheader(); w.writerows(sig_summary)
        print(f"\n{'set':15} {'comparison (B vs A)':26} {'data':12} {'mean Δ':>7}  better/worse/pairs  verdict")
        for x in sig_summary:
            print(f"{x['set']:15} {x['comparison']:26} {x['data']:12} {x['mean_delta']:7.2f}  "
                  f"{x['sig_better']}/{x['sig_worse']}/{x['n_pairs']:<14} {x['verdict']}")

    # Training cost
    cost = []
    for r in runs:
        if r["model"] == "nllb":                         # reference system: no training at all
            d = json.loads((r["dir"] / "summary.json").read_text()) if (r["dir"] / "summary.json").exists() else {}
            cost.append({"run": r["run"], "params_total": d.get("params_total", ""), "params_non_embedding": "",
                         "epochs": 0, "train_hours": 0, "stop_reason": "not trained (zero-shot)",
                         "hardware": f"Kaggle {d.get('gpu_name', '')} (inference only)"})
        elif (r["dir"] / "DONE").exists():
            d = json.loads((r["dir"] / "DONE").read_text())
            cost.append({"run": r["run"], "params_total": d["params"]["total"],
                         "params_non_embedding": d["params"]["non_embedding"], "epochs": d["epochs_run"],
                         "train_hours": d["train_hours"], "stop_reason": d["stop_reason"], "hardware": "Mac M4 (MPS)"})
        elif (r["dir"] / "summary.json").exists():
            d = json.loads((r["dir"] / "summary.json").read_text())
            cost.append({"run": r["run"], "params_total": d["params_total"],
                         "params_non_embedding": d["params_total"] - d["params_embedding"],
                         "epochs": d["epochs_run"], "train_hours": round(d["train_runtime_sec"] / 3600, 3),
                         "stop_reason": "early_stopping_or_cap",
                         "hardware": f"Kaggle {d.get('processes', 1)}x {d['gpu_name']}"})
    if cost:
        with open(OUT / "training_cost.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cost[0])); w.writeheader(); w.writerows(cost)

    (OUT / "signatures.txt").write_text(
        f"chrF++: {CHRF_PP.get_signature()}\nBLEU:   {BLEU_M.get_signature()}\n"
        f"Paired bootstrap: {N_BOOT} resamples, seed {BOOT_SEED}, chrF++\n")

    # Short console view: macro-average on test and the external sets
    print(f"\n{'model':12} {'data':11} {'set':15} {'chrF++':>14} {'BLEU':>14} {'loops%':>7} seeds")
    for s in summary:
        if s["source"] in ("ALL", "MACRO_AVG") and not (s["set"] == "test" and s["source"] == "ALL"):
            pm = lambda m: f"{s[m + '_mean']:6.2f}" + (f" ± {s[m + '_std']:4.2f}" if s[m + "_std"] != "" else "       ")
            label = "test(macro)" if s["set"] == "test" else s["set"]
            print(f"{s['model']:12} {s['data']:11} {label:15} {pm('chrf'):>14} {pm('bleu'):>14} "
                  f"{s['repeat_pct_mean']:7.2f} {s['n_seeds']}")
    print(f"\nWrote {OUT}/scores_runs.csv, scores_summary.csv, significance.csv, significance_summary.csv, "
          f"training_cost.csv, signatures.txt")


if __name__ == "__main__":
    main()
