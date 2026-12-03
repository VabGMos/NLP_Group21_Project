"""Accuracy comparison of all systems and confusion matrices of the Qwen3-4B SNLI test runs.

Numbers are copied from the run logs and from project_3/3_comparisons/comparisons.ipynb
(full SNLI test, 9,824 pairs), so this runs anywhere:

    python -m project_3.reasoning.plot_snli
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent / "figures"
LABELS = ["entailment", "neutral", "contradiction"]

# system: (family, test accuracy %, 95% CI low, high); the CI of P1 was not computed
ACCURACY = {
    "P1 MLP (MPNet sentence emb.)": ("P1/P2", 82.6, np.nan, np.nan),
    "P2 embed-and-pool (MPNet, sum)": ("P1/P2", 78.3, 77.4, 79.0),
    "P2 LSTM (NLI-MPNet)": ("P1/P2", 83.0, 82.3, 83.8),
    "P2 BiGRU (NLI-MPNet, tuned)": ("P1/P2", 85.0, 84.2, 85.7),
    "Qwen2.5-0.5B zero-shot": ("prompting", 75.8, 74.9, 76.7),
    "Qwen2.5-0.5B few-shot": ("prompting", 73.5, 72.6, 74.4),
    "Qwen2.5-0.5B LoRA r=8": ("LoRA", 90.8, 90.2, 91.3),
    "Qwen2.5-0.5B LoRA r=32": ("LoRA", 90.7, 90.2, 91.3),
    "Qwen3-4B no thinking (snli prompt)": ("Qwen3-4B", 78.93, 78.15, 79.71),
    "Qwen3-4B thinking (snli prompt)": ("Qwen3-4B", 83.14, 82.42, 83.84),
}
COLORS = {"P1/P2": "#8aa1b1", "prompting": "#e0a458", "LoRA": "#2a9d6f", "Qwen3-4B": "#b5534f"}

# rows gold, columns predicted (entailment, neutral, contradiction); no invalid outputs
CONFUSION = {
    "No thinking (snli prompt), acc 78.9%": [[3250, 33, 85], [1103, 1370, 746], [31, 72, 3134]],
    "Thinking (snli prompt), acc 83.1%": [[3142, 165, 61], [575, 2527, 117], [16, 722, 2499]],
}


def plot_accuracy(path: Path):
    rows = sorted(ACCURACY.items(), key=lambda kv: kv[1][1])
    names = [n for n, _ in rows]
    fam, acc, lo, hi = (np.array([r[1][i] for r in rows], dtype=object if i == 0 else float) for i in range(4))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(y, acc, xerr=np.nan_to_num(np.vstack([acc - lo, hi - acc])), capsize=3,
            color=[COLORS[f] for f in fam])
    for i, (v, h) in enumerate(zip(acc, hi)):
        ax.text((v if np.isnan(h) else h) + 0.4, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.set_xlim(60, 95)
    ax.set_xlabel("test accuracy (%), 95% bootstrap CI")
    ax.grid(axis="x", alpha=0.3)
    for f, c in COLORS.items():
        ax.bar(0, 0, color=c, label=f)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_confusion(path: Path):
    fig, axes = plt.subplots(1, len(CONFUSION), figsize=(5.5 * len(CONFUSION), 4.6), sharey=True,
                             layout="constrained")
    for k, (ax, (title, m)) in enumerate(zip(axes, CONFUSION.items())):
        m = np.array(m)
        share = m / m.sum(1, keepdims=True)  # per gold class
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{share[i, j]:.0%}\n({m[i, j]})", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(3), LABELS, rotation=20)
        if k == 0:
            ax.set_yticks(range(3), LABELS)
            ax.set_ylabel("gold")
        ax.set_xlabel("predicted")
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="share of gold class")
    fig.savefig(path, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    FIG_DIR.mkdir(exist_ok=True)
    plot_accuracy(FIG_DIR / "accuracy_comparison.png")
    plot_confusion(FIG_DIR / "confusion_matrices.png")
    print("saved to", FIG_DIR)
