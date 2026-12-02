"""Stage 2 (CPU): turn the prediction files into result tables and a figure.

Reads ``<output_dir>/predictions/<model>/<condition>.jsonl`` and writes to ``<output_dir>``:

* ``results_by_condition.csv`` - accuracy (95% bootstrap CI), macro-F1, predicted-label shares;
* ``comparisons.csv``          - each shifted condition against its reference on the *same*
  source_ids: accuracy of both, the change (with a paired bootstrap CI), how often the prediction
  flips, correct->wrong / wrong->correct counts and an exact McNemar p-value;
* ``summary.md`` and ``accuracy_by_condition.png``.

Models listed under ``groups`` in the config (the LoRA seeds) also get a mean +- std row.
Missing prediction files are reported and skipped, never filled in.

    python -m project_3.robustness_eval.summarise
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from project_3.robustness_eval.common import (
    load_config,
    output_dir,
    predictions_path,
    read_jsonl,
)

LABELS = ["entailment", "neutral", "contradiction"]


def bootstrap_mean_ci(values, n_boot: int, seed: int):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def condition_metrics(df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    correct = (df["gold"] == df["pred"]).to_numpy()
    lo, hi = bootstrap_mean_ci(correct, n_boot, seed)
    return {
        "n": len(df),
        "accuracy": float(correct.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "macro_f1": float(f1_score(df["gold"], df["pred"], labels=[0, 1, 2], average="macro", zero_division=0)),
        **{f"pred_{name}": float((df["pred"] == i).mean()) for i, name in enumerate(LABELS)},
    }


def paired_comparison(cond: pd.DataFrame, ref: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Condition vs reference on the shared source_ids (gold labels must agree)."""
    merged = ref.merge(cond, on="source_id", suffixes=("_ref", "_cond"))
    if merged.empty:
        raise ValueError("no shared source_ids")
    if (merged["gold_ref"] != merged["gold_cond"]).any():
        raise ValueError("gold labels differ between condition and reference for the same source_id")
    ok_ref = (merged["pred_ref"] == merged["gold_ref"]).to_numpy()
    ok_cond = (merged["pred_cond"] == merged["gold_cond"]).to_numpy()
    delta = ok_cond.astype(float) - ok_ref.astype(float)
    lo, hi = bootstrap_mean_ci(delta, n_boot, seed)
    lost, gained = int((ok_ref & ~ok_cond).sum()), int((~ok_ref & ok_cond).sum())
    return {
        "n_paired": len(merged),
        "acc_reference": float(ok_ref.mean()),
        "acc_condition": float(ok_cond.mean()),
        "delta": float(delta.mean()),
        "delta_ci_lo": lo,
        "delta_ci_hi": hi,
        "flip_rate": float((merged["pred_ref"] != merged["pred_cond"]).mean()),
        "correct_to_wrong": lost,
        "wrong_to_correct": gained,
        "mcnemar_p": float(binomtest(min(lost, gained), lost + gained, 0.5).pvalue) if lost + gained else 1.0,
    }


def load_predictions(cfg: dict, model: str, condition: str):
    path = predictions_path(cfg, model, condition)
    return pd.DataFrame(read_jsonl(path)) if path.exists() else None


def add_group_rows(table: pd.DataFrame, groups: dict, key_cols: list) -> pd.DataFrame:
    """Append mean/std over the members of every group (e.g. the LoRA seeds)."""
    extra = []
    for name, members in groups.items():
        sub = table[table["model"].isin(members)]
        if sub.empty:
            continue
        numeric = sub.select_dtypes("number").columns.tolist()
        for keys, g in sub.groupby(key_cols):
            keys = keys if isinstance(keys, tuple) else (keys,)
            row = dict(zip(key_cols, keys), model=f"{name} (mean of {g['model'].nunique()})")
            for col in numeric:
                row[col] = g[col].mean()
                row[f"{col}_std"] = g[col].std(ddof=0)
            extra.append(row)
    return pd.concat([table, pd.DataFrame(extra)], ignore_index=True) if extra else table


def build_tables(cfg: dict):
    n_boot, seed = cfg["bootstrap_samples"], cfg["seed"]
    models, conditions = list(cfg["models"]), cfg["conditions"]
    preds, missing = {}, []
    for m in models:
        for c in conditions:
            df = load_predictions(cfg, m, c)
            if df is None:
                missing.append((m, c))
            else:
                preds[(m, c)] = df
    by_condition = pd.DataFrame(
        [{"model": m, "condition": c, **condition_metrics(df, n_boot, seed)} for (m, c), df in preds.items()])
    comparisons = []
    for m in models:
        for comp in cfg["comparisons"]:
            c, r = comp["condition"], comp["reference"]
            if (m, c) in preds and (m, r) in preds:
                comparisons.append({"model": m, "condition": c, "reference": r,
                                    **paired_comparison(preds[(m, c)], preds[(m, r)], n_boot, seed)})
    comparisons = pd.DataFrame(comparisons)
    groups = cfg.get("groups", {})
    if len(by_condition):
        by_condition = add_group_rows(by_condition, groups, ["condition"])
    if len(comparisons):
        comparisons = add_group_rows(comparisons, groups, ["condition", "reference"])
    return by_condition, comparisons, missing


def pct(x) -> str:
    return f"{100 * x:.1f}"


def md_table(wide: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    header = [wide.index.name or ""] + [str(c) for c in wide.columns]
    rows = [[str(i)] + ["" if pd.isna(v) else str(v) for v in r] for i, r in zip(wide.index, wide.to_numpy())]
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def to_markdown(by_condition: pd.DataFrame, comparisons: pd.DataFrame, missing: list) -> str:
    lines = ["# Robustness evaluation", ""]
    if missing:
        lines += ["**Missing predictions (not in the tables):** " + ", ".join(f"{m}/{c}" for m, c in missing), ""]
    if len(by_condition):
        wide = by_condition.assign(cell=by_condition["accuracy"].map(pct)).pivot(
            index="condition", columns="model", values="cell")
        lines += ["## Accuracy (%) per condition", "", md_table(wide), ""]
    if len(comparisons):
        comp = comparisons.assign(
            cell=comparisons.apply(lambda r: f"{100 * r['delta']:+.1f} (flip {pct(r['flip_rate'])})", axis=1),
            pair=comparisons["condition"] + " vs " + comparisons["reference"])
        wide = comp.pivot(index="pair", columns="model", values="cell")
        lines += ["## Change in accuracy vs reference, in points (share of changed predictions)", "",
                  md_table(wide), ""]
    return "\n".join(lines)


def plot(by_condition: pd.DataFrame, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(by_condition["model"].unique())
    conditions = list(by_condition["condition"].unique())
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(conditions) + 2))
    for k, m in enumerate(models):
        sub = by_condition[by_condition["model"] == m].set_index("condition")
        present = [c for c in conditions if c in sub.index]
        ys = [conditions.index(c) + 0.2 * (k - (len(models) - 1) / 2) for c in present]
        acc = 100 * sub.loc[present, "accuracy"].to_numpy()
        err = np.vstack([acc - 100 * sub.loc[present, "ci_lo"].to_numpy(),
                         100 * sub.loc[present, "ci_hi"].to_numpy() - acc])
        ax.errorbar(acc, ys, xerr=np.clip(err, 0, None), fmt="o", label=m, capsize=2)
    ax.set_yticks(range(len(conditions)), conditions)
    ax.invert_yaxis()
    ax.set_xlabel("accuracy % (95% bootstrap interval)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--config", default=None)
    args = a.parse_args(argv)
    cfg = load_config(args.config)
    out = output_dir(cfg)
    by_condition, comparisons, missing = build_tables(cfg)
    if by_condition.empty:
        raise SystemExit(f"No prediction files found under {out / 'predictions'}; run the predict stage first.")
    by_condition.to_csv(out / "results_by_condition.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    md = to_markdown(by_condition, comparisons, missing)
    (out / "summary.md").write_text(md, encoding="utf-8")
    # The figure shows the individual models; the group rows are in the tables.
    plot(by_condition[~by_condition["model"].str.contains(r"\(mean of")], out / "accuracy_by_condition.png")
    print(md)
    print(f"Wrote tables and figure to {out}")


if __name__ == "__main__":
    main()
