"""Evaluate paired raw completions or audit the archived repository predictions."""
import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

from mpdd import CLASSES, ROOT, make_rows, parse, canonical, read, save, stratify


def csvfile(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def check(rows, expected, historical=False, style="direct"):
    gold = {r["uid"]: r["label"] for r in expected}
    if len(rows) != len(gold) or {r["image"] for r in rows} != set(gold):
        raise ValueError("Missing, extra or duplicated holdout predictions")
    for r in rows:
        if r["correct_answer"] != gold[r["image"]]:
            raise ValueError("Inconsistent ground truth")
        if not historical and (parse(r["response"], style) != r["gpt_answer"] or
                               r["format_valid"] != (parse(r["response"], style) is not None)):
            raise ValueError("Stored answer does not match response")
    return {r["image"]: r for r in rows}


def score(rows):
    # Invalid means incorrect in the true class.
    n = len(rows)
    counts = Counter((r["correct_answer"], r["correct_answer"] == r["gpt_answer"]) for r in rows)
    tp, fn, tn, fp = (counts[k] for k in [("A", True), ("A", False), ("B", True), ("B", False)])
    if not (tp + fn) or not (tn + fp):
        raise ValueError("Both positive and negative samples are required")
    tpr, tnr = 100*tp/(tp+fn), 100*tn/(tn+fp)
    return dict(n=n, correct=tp+tn, TP=tp, FN=fn, TN=tn, FP=fp, balanced=(tpr+tnr)/2,
                accuracy=100*(tp+tn)/n, recall=tpr, specificity=tnr,
                precision=100*tp/(tp+fp) if tp+fp else 0, f1=200*tp/(2*tp+fp+fn),
                valid_pct=100*mean(r["format_valid"] for r in rows),
                invalid=sum(r["gpt_answer"] not in ("A", "B") for r in rows),
                avg_chars=mean(len(r["response"]) for r in rows))


def metrics(name, rows):
    parts = [dict(setting=name, category=c, **score([r for r in rows if r["image"].startswith(c+"/")]))
             for c in CLASSES]
    global_ = score(rows)
    for k in ("balanced", "precision", "recall", "specificity", "f1"):
        global_["macro_"+k] = mean(r[k] for r in parts)
    return dict(setting=name, **global_), parts


def historical(out):
    archive = ROOT / "deliverables"
    _, test = make_rows()
    out.mkdir(parents=True, exist_ok=True)
    result, categories = [], []
    for setting in csv.DictReader(read(archive / "summary.csv").splitlines()):
        name = setting["setting"]
        rows = json.loads(read(archive / "results" / name / "answers.json"))
        check(rows, test, historical=True)
        summary, parts = metrics(name, rows)
        if not math.isclose(summary["macro_balanced"], float(setting["macro_average"]), abs_tol=1e-8):
            raise ValueError(f"Recomputed score failed for {name}")
        result.append(summary)
        categories.extend(parts)
    csvfile(out / "historical.csv", result)
    csvfile(out / "historical_by_class.csv", categories)
    print("Reproduced", len(result), "archived scores using", len(test), "queries each")


def compare(out):
    rows = json.loads(read(out / "eval_manifest.json"))
    config = json.loads(read(out / "experiment.json"))["args"]
    style = config.get("style", "direct")
    _, test = make_rows(config["seed"], style)
    if rows != stratify(test, config["eval_per_cell"], config["seed"]):
        raise ValueError("Mismatch with held-out images, references, prompts or labels")
    results, cats, by_id = [], [], []
    names = ["sft", "grpo"]
    if (out / "base.json").is_file():
        names.append("base")
    for name in names:
        preds = json.loads(read(out / (name + ".json")))
        by_id.append(check(preds, rows, style=style))
        summary, parts = metrics(name, preds)
        summary["avg_tokens_incl_eos"] = mean(r["tokens_incl_eos"] for r in preds)
        summary["canonical_pct"] = 100*mean(canonical(r["response"], style) for r in preds)
        results.append(summary)
        cats.extend(parts)
    changes = []
    for k, x in by_id[0].items():
        y = by_id[1][k]
        a, b = (int(r["correct_answer"] == r["gpt_answer"]) for r in (x, y))
        changes.append(dict(image=k, label=x["correct_answer"], sft=x["response"], grpo=y["response"],
                            change=b-a))
    csvfile(out / "summary.csv", results)
    csvfile(out / "by_class.csv", cats)
    csvfile(out / "paired.csv", changes)
    fixed = sum(r["change"] == 1 for r in changes)
    lost = sum(r["change"] == -1 for r in changes)
    n = fixed+lost
    p = min(1.0, 2*sum(math.comb(n, i) for i in range(min(fixed, lost)+1))/2**n)
    diff = dict(n=len(rows), corrected=fixed, regressed=lost,
                unchanged=len(rows)-n, exact_mcnemar_p_for_accuracy=p,
                delta_pp={k: results[1][k]-results[0][k] for k in
                          ["macro_balanced","accuracy","macro_recall","macro_precision","macro_f1","valid_pct"]})
    save(out / "paired.json", diff)
    print(json.dumps(dict(summary=results, paired=diff), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    (historical if args.archive else compare)(args.out)
