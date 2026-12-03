"""Figures for the robustness evaluation (seaborn), from the eval job log.

Reads the log written by project_3/eval_robustness.sh (per-condition accuracy lines and the paired
"change vs reference" table), plus ``figures/model_costs.json`` (see costs.py), and writes PNGs to
``project_3/robustness_eval/figures/``:

  1_accuracy_all.png      accuracy of every model on every condition (bars, 95% Wilson intervals, LoRA seeds as dots)
  2_accuracy_heatmap.png  the same numbers as an annotated heatmap
  3_change_vs_reference.png  accuracy change and prediction-flip rate of each shifted set vs its reference
  4_cost_scatter.png      accuracy vs inference FLOPs / trained parameters / training FLOPs, colour = dataset
  5_flips_vs_drop.png     prediction flips vs net accuracy drop (flips hide changes the net drop does not show)
  6_language_ladder.png   English -> German -> Swiss German on the same items

    python -m project_3.robustness_eval.plots --log project_3/robustness_eval/eval-robustness_29884205.out

The `*_filtered` paraphrase sets are left out: the log shows them identical to the unfiltered sets.
"""

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from project_3.robustness_eval.common import REPO_ROOT
from project_3.robustness_eval.costs import FIGURES_DIR, load_costs

DEFAULT_LOG = REPO_ROOT / "project_3" / "robustness_eval" / "eval-robustness_29884205.out"
LORA_SEEDS = ["lora_s0", "lora_s1", "lora_s2"]
FAMILY = {"zero_shot": "Zero-shot", "few_shot": "Few-shot (2 per label)", **{s: "LoRA (3 seeds)" for s in LORA_SEEDS}}
FAMILY_ORDER = ["Zero-shot", "Few-shot (2 per label)", "LoRA (3 seeds)"]
PALETTE = dict(zip(FAMILY_ORDER, sns.color_palette("Set2", 3)))
CONDITION_ORDER = [
    "original_en", "xnli_en", "xnli_de", "swiss_matched_en", "swiss_matched_de", "swiss_gsw",
    "paraphrase_original", "paraphrase_premise", "paraphrase_hypothesis",
    "attack_control", "attack_negation", "attack_long_premise", "attack_typo",
]
GROUP = {c: g for g, cs in {
    "in-distribution": ["original_en"], "language shift": CONDITION_ORDER[1:6],
    "paraphrase": CONDITION_ORDER[6:9], "adversarial": CONDITION_ORDER[9:]}.items() for c in cs}
SHORT = {"paraphrase_original": "para_original", "paraphrase_premise": "para_premise",
         "paraphrase_hypothesis": "para_hypothesis", "attack_long_premise": "attack_long_prem"}


def parse_log(path) -> tuple:
    """(accuracy table, comparison table) from the eval job log."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    acc = pd.DataFrame(
        [(m, c, int(n), float(a)) for m, c, n, a in
         re.findall(r"^\[(\w+)\] (\w+): n=(\d+) acc=([\d.]+)", text, flags=re.MULTILINE)],
        columns=["model", "condition", "n", "accuracy"])
    section = text.split("## Change in accuracy", 1)[1]
    rows = [ln for ln in section.splitlines() if ln.startswith("|")]
    header = [c.strip() for c in rows[0].strip("|").split("|")]
    comp = []
    for ln in rows[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        cond, ref = cells[0].split(" vs ")
        for model, cell in zip(header[1:], cells[1:]):
            m = re.match(r"([+-][\d.]+) \(flip ([\d.]+)\)", cell)
            if m:
                comp.append((model, cond, ref, float(m[1]), float(m[2])))
    comp = pd.DataFrame(comp, columns=["model", "condition", "reference", "delta_pts", "flip_pct"])
    return acc, comp[comp["model"].isin(FAMILY)]


def keep(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["condition"].str.endswith("_filtered")].copy()


def wilson(p, n, z=1.96):
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def family_means(acc: pd.DataFrame) -> pd.DataFrame:
    acc = acc.assign(family=acc["model"].map(FAMILY))
    return acc.groupby(["family", "condition"], as_index=False).agg(accuracy=("accuracy", "mean"), n=("n", "first"))


def label(c: str, n_by_cond: dict) -> str:
    return f"{SHORT.get(c, c)}  (n={n_by_cond[c]:,})"


def fig_accuracy_all(acc: pd.DataFrame, out) -> None:
    fam = family_means(acc)
    n_by = fam.groupby("condition")["n"].first().to_dict()
    fam["pct"] = 100 * fam["accuracy"]
    fig, ax = plt.subplots(figsize=(10, 9))
    sns.barplot(data=fam, y="condition", x="pct", hue="family", order=CONDITION_ORDER, hue_order=FAMILY_ORDER,
                palette=PALETTE, errorbar=None, ax=ax, orient="h")
    bars = [c for c in ax.containers if len(c) == len(CONDITION_ORDER)]
    for container, family in zip(bars, FAMILY_ORDER):
        sub = fam[fam["family"] == family].set_index("condition")
        for bar, cond in zip(container, CONDITION_ORDER):
            p, n = sub.loc[cond, "accuracy"], sub.loc[cond, "n"]
            lo, hi = wilson(p, n)
            y = bar.get_y() + bar.get_height() / 2
            ax.plot([100 * lo, 100 * hi], [y, y], color="black", lw=1.2)
            ax.text(103, y, f"{100 * p:.1f}", va="center", fontsize=8)
    seeds = acc[acc["model"].isin(LORA_SEEDS)].assign(pct=lambda d: 100 * d["accuracy"])
    for bar, cond in zip(bars[2], CONDITION_ORDER):
        y = bar.get_y() + bar.get_height() / 2
        ax.scatter(seeds.loc[seeds["condition"] == cond, "pct"], [y] * 3, s=14, color="white",
                   edgecolor="black", zorder=5, linewidths=0.7)
    ax.set_yticks(range(len(CONDITION_ORDER)), [label(c, n_by) for c in CONDITION_ORDER])
    ax.set_xlim(0, 110)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("accuracy % (black lines: 95% Wilson interval; white dots: the three LoRA seeds)")
    ax.set_ylabel("")
    ax.set_title("Accuracy on every evaluation set")
    for edge in (0.5, 5.5, 8.5):
        ax.axhline(edge, color="grey", lw=0.8, ls=":")
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False)
    sns.despine()
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_heatmap(acc: pd.DataFrame, out) -> None:
    fam = family_means(acc)
    wide = fam.pivot(index="family", columns="condition", values="accuracy").loc[FAMILY_ORDER, CONDITION_ORDER] * 100
    fig, ax = plt.subplots(figsize=(13, 3.6))
    sns.heatmap(wide, annot=True, fmt=".1f", cmap="rocket_r", vmin=20, vmax=95, linewidths=0.5, ax=ax,
                cbar_kws={"label": "accuracy %"}, annot_kws={"fontsize": 8})
    ax.set_xticklabels([SHORT.get(c, c) for c in CONDITION_ORDER], rotation=40, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Accuracy % (LoRA = mean of 3 seeds; swiss_* have only 15 items)")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def comparison_order(comp: pd.DataFrame) -> list:
    pairs = comp[["condition", "reference"]].drop_duplicates()
    pairs = pairs.assign(k=pairs["condition"].map(CONDITION_ORDER.index)).sort_values("k", kind="stable")
    return [f"{c} vs {r}" for c, r in pairs[["condition", "reference"]].itertuples(index=False)]


def fig_change(comp: pd.DataFrame, out) -> None:
    comp = comp.assign(family=comp["model"].map(FAMILY), pair=comp["condition"] + " vs " + comp["reference"])
    agg = comp.groupby(["family", "pair"], as_index=False).agg(delta=("delta_pts", "mean"), flip=("flip_pct", "mean"))
    order = comparison_order(comp)
    d = agg.pivot(index="pair", columns="family", values="delta").loc[order, FAMILY_ORDER]
    f = agg.pivot(index="pair", columns="family", values="flip").loc[order, FAMILY_ORDER]
    annot = d.round(1).astype(str) + "\n(" + f.round(0).astype(int).astype(str) + "% flip)"
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    sns.heatmap(d, annot=annot, fmt="", cmap="Reds_r", vmin=-60, vmax=0, linewidths=0.5, ax=ax,
                cbar_kws={"label": "accuracy change (points)"}, annot_kws={"fontsize": 8})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Change in accuracy vs the reference set, same items\n(in brackets: share of predictions that changed)")
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_cost(acc: pd.DataFrame, costs: dict, out) -> None:
    fam = family_means(acc)
    per_family = {}
    for name, c in costs["models"].items():
        per_family.setdefault(FAMILY[name], c)
    fam["GFLOPs per example"] = fam["family"].map(lambda f: per_family[f]["flops_per_example"] / 1e9)
    fam["trained parameters (M)"] = fam["family"].map(lambda f: per_family[f]["params_trained"] / 1e6)
    fam["training PFLOPs (est.)"] = fam["family"].map(lambda f: per_family[f]["train_flops"] / 1e15)
    fam["pct"] = 100 * fam["accuracy"]
    palette = dict(zip(CONDITION_ORDER, sns.color_palette("tab20", len(CONDITION_ORDER))))
    markers = {"Zero-shot": "o", "Few-shot (2 per label)": "s", "LoRA (3 seeds)": "^"}
    train_pf = per_family["LoRA (3 seeds)"]["train_flops"] / 1e15
    lora = per_family["LoRA (3 seeds)"]
    flops_ticks = {f: per_family[f]["flops_per_example"] / 1e9 for f in FAMILY_ORDER}
    panels = [("GFLOPs per example", "log", "inference cost per pair (GFLOPs, log scale)",
               (list(flops_ticks.values()), [f"{f.split(' (')[0]}\n{v:.0f}" for f, v in flops_ticks.items()])),
              ("trained parameters (M)", "symlog", "trained parameters (millions, symlog)",
               ([0, 1, lora["params_trained"] / 1e6], ["0\n(prompting)", "1", f"{lora['params_trained'] / 1e6:.2f}\n(LoRA)"])),
              ("training PFLOPs (est.)", "symlog", "one-off fine-tuning cost (PFLOPs, symlog)",
               ([0, 1, 10, train_pf], ["0\n(prompting)", "1", "10", f"{train_pf:.0f}\n(LoRA)"]))]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4), sharey=True)
    for ax, (col, scale, xlabel, (ticks, tick_labels)) in zip(axes, panels):
        for cond, g in fam.groupby("condition"):
            g = g.sort_values(col)
            ax.plot(g[col], g["pct"], color=palette[cond], alpha=0.35, lw=1)
        sns.scatterplot(data=fam, x=col, y="pct", hue="condition", hue_order=CONDITION_ORDER, palette=palette,
                        style="family", markers=markers, s=75, edgecolor="black", linewidth=0.5, ax=ax,
                        legend="full" if ax is axes[-1] else False)
        ax.set_xscale(scale, **({"linthresh": 1} if scale == "symlog" else {}))
        ax.minorticks_off()
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(*((min(ticks) * 0.8, max(ticks) * 1.25) if scale == "log" else (-0.2, ticks[-1] * 1.4)))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("accuracy %")
        ax.grid(alpha=0.3)
    handles, labels = axes[-1].get_legend_handles_labels()
    axes[-1].legend_.remove()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, title="dataset / model")
    total = costs["params_base_total"] / 1e6
    fig.suptitle(f"Accuracy vs cost, one colour per dataset. All models share the {total:.0f}M-parameter Qwen2.5-0.5B "
                 "backbone; LoRA adds 4.3M trained parameters (0.9%)", y=0.995, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_flips(comp: pd.DataFrame, out) -> None:
    comp = comp.assign(family=comp["model"].map(FAMILY), drop=-comp["delta_pts"],
                       kind=comp["condition"].map(GROUP))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    top = max(comp["flip_pct"].max(), comp["drop"].max()) + 5
    ax.plot([0, top], [0, top], color="grey", ls="--", lw=1)
    sns.scatterplot(data=comp, x="drop", y="flip_pct", hue="family", hue_order=FAMILY_ORDER, palette=PALETTE,
                    style="kind", s=70, edgecolor="black", linewidth=0.5, ax=ax)
    ax.set_xlabel("net accuracy drop vs reference (points)")
    ax.set_ylabel("predictions that changed (%)")
    ax.set_title("Many predictions flip even when accuracy barely moves\n"
                 "(each point: one model/seed and comparison; dashed: flips = net drop)", fontsize=10)
    ax.set_xlim(min(0, comp["drop"].min() - 2), top)
    ax.set_ylim(0, top)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_language(acc: pd.DataFrame, out) -> None:
    ladders = {"XNLI (n=5,010 items)": ["xnli_en", "xnli_de"],
               "Same 15 XNLI items (Swiss German written by hand)": ["swiss_matched_en", "swiss_matched_de", "swiss_gsw"]}
    names = {"xnli_en": "English", "xnli_de": "German", "swiss_matched_en": "English",
             "swiss_matched_de": "German", "swiss_gsw": "Swiss German"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, gridspec_kw={"width_ratios": [2, 3]})
    for ax, (title, conds) in zip(axes, ladders.items()):
        d = acc[acc["condition"].isin(conds)].assign(
            family=lambda x: x["model"].map(FAMILY), language=lambda x: x["condition"].map(names),
            pct=lambda x: 100 * x["accuracy"])
        order = [names[c] for c in conds]
        d["language"] = pd.Categorical(d["language"], categories=order, ordered=True)
        d = d.sort_values("language")
        sns.lineplot(data=d, x="language", y="pct", hue="family", hue_order=FAMILY_ORDER, palette=PALETTE,
                     marker="o", markersize=8, errorbar="sd", ax=ax, sort=False)
        ax.set_xlim(-0.2, len(order) - 0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("accuracy %")
        ax.grid(alpha=0.3)
        if ax is axes[0]:
            ax.legend_.remove()
    axes[1].legend(title="", fontsize=8, loc="upper right")
    fig.suptitle("Language shift: accuracy falls from English to German to Swiss German (band: std over LoRA seeds)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main(argv=None) -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--log", default=str(DEFAULT_LOG), help="eval job log written by eval_robustness.sh")
    args = a.parse_args(argv)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    acc, comp = parse_log(args.log)
    acc, comp = keep(acc), keep(comp)
    expected = len(FAMILY) * len(CONDITION_ORDER)
    if len(acc) != expected:
        raise SystemExit(f"Expected {expected} accuracy lines in the log, found {len(acc)}; is the log complete?")
    acc.to_csv(FIGURES_DIR / "accuracy_from_log.csv", index=False)
    comp.to_csv(FIGURES_DIR / "comparisons_from_log.csv", index=False)
    costs = load_costs()
    fig_accuracy_all(acc, FIGURES_DIR / "1_accuracy_all.png")
    fig_heatmap(acc, FIGURES_DIR / "2_accuracy_heatmap.png")
    fig_change(comp, FIGURES_DIR / "3_change_vs_reference.png")
    fig_cost(acc, costs, FIGURES_DIR / "4_cost_scatter.png")
    fig_flips(comp, FIGURES_DIR / "5_flips_vs_drop.png")
    fig_language(acc, FIGURES_DIR / "6_language_ladder.png")
    print(f"Wrote 6 figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
