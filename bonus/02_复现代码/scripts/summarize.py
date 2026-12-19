"""Recompute paired MPDD results from the compact log archive on CPU."""
import argparse
import json
import math
import statistics
from pathlib import Path
from zipfile import ZipFile

from mpdd import grounded, make_rows, parse, reward, stratify
from report import check, csvfile, metrics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(archive, output):
    summary, classes, training = [], [], []
    baseline = None
    for mode in ("combined", "grounded"):
        def load(name):
            return json.loads(archive.read(f"{mode}/{name}.json"))

        cfg = load("experiment")
        args = cfg["args"].copy()
        require(args.pop("reward_mode") == mode, "Reward mode mismatch")
        args.pop("out")
        style = args["style"]
        train, test = make_rows(args["seed"], style)
        test = stratify(test, args["eval_per_cell"], args["seed"])
        pool = {x["uid"]: x for x in stratify(train, args["rl_per_cell"], args["seed"] + 1)}
        groups = [json.loads(line) for line in archive.read(f"{mode}/groups.jsonl").splitlines()]
        logs = [x for x in load("grpo_log") if "grad_norm" in x]
        require(len(groups) == len(logs) == args["steps"], "Incomplete training log")
        for step, (g, log) in enumerate(zip(groups, logs), 1):
            t = pool[g["uid"]]
            require(g["step"] == log["step"] == step and t["label"] == g["label"], "Step mismatch")
            scores = [grounded(x, t["label"], style, t["target"]) if mode == "grounded"
                      else reward(x, t["label"], mode, style) for x in g["outputs"]]
            require(len(scores) == args["group"] and scores == g["rewards"], "Reward mismatch")
            require(math.isclose(statistics.stdev(scores), log["reward_std"], abs_tol=1e-5)
                    and math.isclose(statistics.mean(scores), log["reward"], abs_tol=1e-5)
                    and math.isfinite(log["grad_norm"]), "Invalid training statistics")
        training.append(dict(method=mode, steps=len(groups),
                             mixed_decisions=sum({parse(x, style) for x in g["outputs"]} >= {"A","B"}
                                                 for g in groups),
                             nonzero_gradients=sum(x["grad_norm"] > 0 for x in logs),
                             update_l2=round(load("updates")["lora_delta_l2"], 6)))
        sft = check(load("sft"), test, style=style)
        paired = (args, cfg["input_lora_sha256"], [g["uid"] for g in groups], sft)
        if baseline is None:
            baseline = paired
        else:
            require(paired == baseline, "Unmatched configuration, adapter, training order or baseline")
        after = check(load("grpo"), test, style=style)
        for name, predictions in [("sft", sft), (mode, after)]:
            if name == "sft" and mode == "grounded":
                continue
            m, parts = metrics(name, list(predictions.values()))
            summary.append(dict(method=name, n=m["n"], correct=m["correct"],
                                macro_balanced_pct=round(m["macro_balanced"], 4),
                                accuracy_pct=round(m["accuracy"], 4),
                                macro_recall_pct=round(m["macro_recall"], 4),
                                macro_f1_pct=round(m["macro_f1"], 4),
                                false_negatives=m["FN"], false_positives=m["FP"], invalid=m["invalid"]))
            for r in parts:
                classes.append(dict(method=name, category=r["category"], n=r["n"],
                                    balanced_pct=round(r["balanced"], 4),
                                    false_negatives=r["FN"], false_positives=r["FP"]))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("overall", summary), ("by_category", classes), ("training", training)]:
        csvfile(output / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    with ZipFile(options.logs) as archive:
        summarize(archive, options.out)
