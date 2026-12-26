"""Figure 8: scores of the hold-out models on clean and on windowed external slices.

Run from the repository root:  python score_figure.py   ->  figures/11_external_scores.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plotstyle

TAB, FIG = Path("results/tables"), Path("figures")
MODELS = ["ResNet18 fine-tuned", "ResNet18 features + LR", "Small CNN (scratch)"]
INPUTS = [("clean", "clean slices"), ("png", "windowed PNG")]

plotstyle.apply()
FIG.mkdir(exist_ok=True)
y = pd.read_csv(TAB / "10_external_index.csv")["label"].to_numpy()
scores = pd.read_csv(TAB / "10_external_predictions.csv")
best = pd.read_csv(TAB / "11_threshold_analysis.csv").groupby("model")["best_threshold"].first()
bins = np.linspace(0, 1, 21)

fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharex=True, sharey=True)
for j, model in enumerate(MODELS):
    for i, (key, name) in enumerate(INPUTS):
        ax, p = axes[i, j], scores[f"saved models | {key} | {model}"].to_numpy()
        for label, modality, text in [(0, "CT", "CT"), (1, "MR", "MRI")]:
            q = p[y == label]
            ax.hist(q, bins, weights=np.full(len(q), 1 / len(q)), color=plotstyle.MOD_COLORS[modality], alpha=0.55, label=text)
        ax.axvline(0.5, color="black", lw=1.2, ls="--", label="threshold 0.5")
        if key == "png":
            ax.axvline(best[model], color="black", lw=1.2, ls=":", label="best threshold")
        ax.set_title(f"{model}\n{name}", fontsize=10.5)
        if i == 1:
            ax.set_xlabel("score (probability of MRI)")
        if j == 0:
            ax.set_ylabel("share of slices")
axes[0, 0].set_ylim(0, 1)
handles, labels = axes[1, 0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.05))
plotstyle.save(fig, FIG / "11_external_scores.png", show=False)
