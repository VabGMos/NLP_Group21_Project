import numpy as np
import pandas as pd
import pytest

from project_3.robustness_eval import summarise
from project_3.robustness_eval.predict import softmax


def preds(golds, predicted, ids=None):
    ids = ids or [f"s{i}" for i in range(len(golds))]
    return pd.DataFrame({"source_id": ids, "gold": golds, "pred": predicted})


def test_paired_comparison_counts_flips_and_delta():
    gold = [0, 1, 2, 0, 1, 2]
    ref = preds(gold, [0, 1, 2, 0, 1, 0])  # 5/6 correct
    cond = preds(gold, [0, 2, 2, 1, 1, 2])  # 4/6 correct; s1 lost, s3 lost, s5 gained
    out = summarise.paired_comparison(cond, ref, n_boot=200, seed=0)
    assert out["n_paired"] == 6
    assert out["correct_to_wrong"] == 2 and out["wrong_to_correct"] == 1
    assert out["delta"] == pytest.approx(-1 / 6)
    assert out["flip_rate"] == pytest.approx(3 / 6)  # s1, s3, s5 changed
    assert 0 <= out["mcnemar_p"] <= 1


def test_paired_comparison_uses_only_shared_source_ids():
    ref = preds([0, 1, 2], [0, 1, 2], ["a", "b", "c"])
    cond = preds([0, 2], [0, 0], ["a", "c"])  # "b" was skipped in the shifted set
    out = summarise.paired_comparison(cond, ref, n_boot=50, seed=0)
    assert out["n_paired"] == 2
    assert out["acc_reference"] == 1.0  # reference accuracy is on the shared items only


def test_paired_comparison_rejects_gold_mismatch():
    with pytest.raises(ValueError):
        summarise.paired_comparison(preds([0], [0], ["a"]), preds([1], [1], ["a"]), n_boot=10, seed=0)


def test_group_rows_mean_and_std():
    table = pd.DataFrame({"model": ["s0", "s1", "other"], "condition": ["c"] * 3, "accuracy": [0.8, 0.9, 0.1]})
    out = summarise.add_group_rows(table, {"lora": ["s0", "s1"]}, ["condition"])
    row = out[out["model"].str.startswith("lora")].iloc[0]
    assert row["accuracy"] == pytest.approx(0.85) and row["accuracy_std"] == pytest.approx(0.05)


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [-1000.0, -1001.0, -1002.0]]))
    assert np.allclose(p.sum(axis=1), 1) and np.all(p >= 0)


def test_end_to_end_tables_skip_missing_and_group_seeds(tmp_path):
    import json

    cfg = {
        "seed": 0, "bootstrap_samples": 50, "output_dir": str(tmp_path), "data_dir": str(tmp_path),
        "conditions": ["original_en", "attack_typo", "attack_negation"],
        "comparisons": [{"condition": "attack_typo", "reference": "original_en"},
                        {"condition": "attack_negation", "reference": "original_en"}],
        "models": {"m_s0": {}, "m_s1": {}},
        "groups": {"m": ["m_s0", "m_s1"]},
    }
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 3, 60)
    for model in cfg["models"]:
        for cond, n in (("original_en", 60), ("attack_typo", 55)):  # typo skipped 5 items; negation not run
            d = tmp_path / "predictions" / model
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"{cond}.jsonl", "w") as fh:
                fh.writelines(json.dumps({"id": f"{cond}:{i}", "source_id": f"s{i}", "gold": int(gold[i]),
                                         "pred": int(gold[i]) if i % 4 else 0, "probs": [0.3, 0.3, 0.4]}) + "\n" for i in range(n))
    by_condition, comparisons, missing = summarise.build_tables(cfg)
    assert sorted(missing) == [("m_s0", "attack_negation"), ("m_s1", "attack_negation")]
    assert set(comparisons["condition"]) == {"attack_typo"}
    assert (comparisons[comparisons["model"] == "m_s0"]["n_paired"] == 55).all()
    assert any(str(m).startswith("m (mean of 2)") for m in by_condition["model"])
    md = summarise.to_markdown(by_condition, comparisons, missing)
    assert "Missing predictions" in md and "attack_typo vs original_en" in md


def test_parse_eval_log(tmp_path):
    from project_3.robustness_eval.plots import parse_log

    log = tmp_path / "eval.out"
    log.write_text(
        "[zero_shot] original_en: n=100 acc=0.7500 (3s)\n[lora_s0] original_en: n=100 acc=0.9000 (1s)\n"
        "## Change in accuracy vs reference, in points (share of changed predictions)\n\n"
        "| pair | few_shot | lora (mean of 3) | lora_s0 | zero_shot |\n|---|---|---|---|---|\n"
        "| attack_typo vs original_en | -8.4 (flip 20.2) | -6.8 (flip 10.6) | -7.2 (flip 10.7) | -7.1 (flip 17.1) |\n",
        encoding="utf-8",
    )
    acc, comp = parse_log(log)
    assert acc.to_dict("records")[1] == {"model": "lora_s0", "condition": "original_en", "n": 100, "accuracy": 0.9}
    assert set(comp["model"]) == {"few_shot", "lora_s0", "zero_shot"}  # the "mean of 3" column is recomputed, not parsed
    row = comp[comp["model"] == "lora_s0"].iloc[0]
    assert (row["delta_pts"], row["flip_pct"], row["reference"]) == (-7.2, 10.7, "original_en")
