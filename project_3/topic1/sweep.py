"""Topic 1 sweep: choose prompts on SNLI validation, then score them on SNLI test.

Prompt choices are made on a fixed 2,000-pair sample of the validation split, one factor
at a time, keeping the best setting found so far (highest accuracy; ties go to the
earlier, cheaper setting). Stages follow the questions of the Project 3 handout, topic 1:

  1 framing x decision rule  (letters / words / yes-maybe-no;  score / greedy)
  2 instruction              (minimal / definitions / course)
  3 number of demonstrations (0, 1, 2, 3 per class)
  4 order of demonstrations  (grouped / shuffled / reversed)
  5 choice of demonstrations (demo seeds 0, 1, 2)
  6 placement of demos       (system message / chat turns)
  7 sampling                 (temperature 0.3 / 0.7 / 1.0, top-p 0.9, 3 seeds each;
                              greedy is the reference)
  8 test                     the best 0-shot prompt and the best few-shot prompt on the
                             full SNLI test split (9,824 pairs), for the comparison with
                             the Project 2 BiGRU (84.96% on the same split)

Stages 4-6 are about demonstrations, so they use the best k >= 1 from stage 3 even if
0-shot won. Runs whose results file exists are skipped, so the sweep can be resumed.

    project_3/.venv/bin/python -m project_3.topic1.sweep            # run everything
    project_3/.venv/bin/python -m project_3.topic1.sweep --dry_run  # list the runs only
"""

import argparse
import json

from project_3.topic1.run import RESULTS_DIR, parse_args, run

BASE = dict(framing="letters", instruction="minimal", shots=0, order="grouped",
            demo_seed=0, placement="system", decision="score")


def name_of(cfg: dict, eval_set: str = "val") -> str:
    n = f"t1_{eval_set}_{cfg['framing']}_{cfg['instruction']}_k{cfg['shots']}"
    if cfg["shots"]:
        n += f"_{cfg['order']}_ds{cfg['demo_seed']}_{cfg['placement']}"
    n += f"_{cfg['decision']}"
    if cfg["decision"] == "sample":
        n += f"_t{cfg['temperature']}_p{cfg['top_p']}_ss{cfg['sample_seed']}"
    return n


class Sweep:
    def __init__(self, dry_run: bool):
        self.dry_run, self.clf, self.log = dry_run, None, []

    def evaluate(self, stage: str, cfg: dict, eval_set: str = "val") -> float:
        name = name_of(cfg, eval_set)
        path = RESULTS_DIR / f"{name}.json"
        if path.exists():
            acc = json.loads(path.read_text())["metrics"]["accuracy"]
        elif self.dry_run:
            acc = 0.0
        else:
            if self.clf is None:
                from project_3.topic1.model import PromptClassifier
                self.clf = PromptClassifier()
            argv = ["--name", name, "--eval_set", eval_set]
            for k, v in cfg.items():
                argv += [f"--{k}", str(v)]
            acc = run(parse_args(argv), self.clf)["metrics"]["accuracy"]
        self.log.append(dict(stage=stage, name=name, eval_set=eval_set, accuracy=acc))
        print(f"[{stage}] {name}: {acc:.4f}", flush=True)
        return acc

    def best(self, stage: str, cfgs: list) -> dict:
        scores = [self.evaluate(stage, c) for c in cfgs]
        return cfgs[max(range(len(cfgs)), key=lambda i: (scores[i], -i))]


def main(dry_run: bool = False):
    s = Sweep(dry_run)
    # 1 framing x decision rule (0-shot, minimal instruction)
    best0 = s.best("1 framing", [dict(BASE, framing=f, decision=d)
                                 for f in ["letters", "words", "yes_maybe_no"] for d in ["score", "greedy"]])
    # 2 instruction (still 0-shot): this is the best 0-shot prompt
    best0 = s.best("2 instruction", [dict(best0, instruction=i) for i in ["minimal", "definitions", "course"]])
    # 3 number of demonstrations
    shot_cfgs = [dict(best0, shots=k) for k in [0, 1, 2, 3]]
    best_k = s.best("3 shots", shot_cfgs)
    demo = s.best("3 shots (k>=1)", shot_cfgs[1:]) if best_k["shots"] == 0 else best_k
    # 4 order, 5 choice, 6 placement of demonstrations (all at the best k >= 1)
    demo = s.best("4 order", [dict(demo, order=o) for o in ["grouped", "shuffled", "reversed"]])
    demo = s.best("5 demo choice", [dict(demo, demo_seed=d) for d in [0, 1, 2]])
    demo = s.best("6 placement", [dict(demo, placement=p) for p in ["system", "chat"]])
    best = s.best("best prompt", [best_k, demo])
    # 7 sampling vs greedy decoding, on the best prompt
    s.evaluate("7 sampling", dict(best, decision="greedy"))
    for t in [0.3, 0.7, 1.0]:
        for seed in [0, 1, 2]:
            s.evaluate("7 sampling", dict(best, decision="sample", temperature=t, top_p=0.9, sample_seed=seed))
    # 8 the chosen prompts, once, on the full SNLI test split: always the best 0-shot and
    # the best few-shot prompt, so both can be compared with the BiGRU
    s.evaluate("8 test", best0, eval_set="test")
    s.evaluate("8 test", demo, eval_set="test")
    print("\nbest 0-shot prompt: ", name_of(best0), "\nbest few-shot prompt:", name_of(demo),
          "\nbest overall (val):  ", name_of(best))
    if not dry_run:
        (RESULTS_DIR / "t1_sweep_log.json").write_text(json.dumps(
            {"best_0shot": best0, "best_fewshot": demo, "best": best, "runs": s.log}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry_run", action="store_true")
    main(p.parse_args().dry_run)
