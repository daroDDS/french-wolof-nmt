"""Figure 1: learning curves (test macro chrF++ vs training pairs). Numbers from results/scores_summary.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sizes = [21981, 43959, 87905]
lstm = ([17.41, 24.52, 31.28], [2.08, 2.89, 0.28])
trf = ([18.72, 26.34, 29.89], [6.32, 0.54, 1.51])
mt5_sizes, mt5 = [21981, 43959, 87905], [28.67, 32.75, 36.16]
nllb = 21.87

plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=200)
ax.errorbar(sizes, lstm[0], yerr=lstm[1], marker="o", color="black", capsize=3, label="LSTM + attention (3 seeds)")
ax.errorbar(sizes, trf[0], yerr=trf[1], marker="s", color="dimgray", linestyle="--", capsize=3,
            label="Transformer from scratch (3 seeds)")
ax.plot(mt5_sizes, mt5, marker="^", color="black", linestyle=":", markersize=7, label="mT5-small fine-tuned (1 run)")
ax.axhline(nllb, color="gray", linewidth=0.8, linestyle="-.", label="NLLB-200 600M, zero-shot")
ax.set_xscale("log")
ax.set_xticks(sizes)
ax.set_xticklabels(["22k\n(25%)", "44k\n(50%)", "88k\n(100%)"])
ax.minorticks_off()
ax.set_xlabel("Training sentence pairs (log scale)")
ax.set_ylabel("Test chrF++ (macro-avg.)")
ax.set_ylim(10, 38)
ax.grid(axis="y", color="lightgray", linewidth=0.5)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("fig_learning_curves.png")
print("saved")
