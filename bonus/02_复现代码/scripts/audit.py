"""CPU audit of archived pilot runs, plus counterfactual reward replay."""
import json
from math import isclose
from statistics import mean, stdev
from mpdd import ROOT, STYLES, make_rows, stratify, read, reward, grounded, canonical
from report import check, metrics, csvfile


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def audit():
    results, changed, diagnostics = [], [], []
    cohorts = []
    for style in STYLES:
        folder = ROOT / "pilot" / style

        def load(key):
            return json.loads(read(folder / (key + ".json")))

        args = load("experiment")["args"]
        train, test = make_rows(args["seed"], style)
        hold = stratify(test, args["eval_per_cell"], args["seed"])
        pool = {r["uid"]: r for r in stratify(train, args["rl_per_cell"], args["seed"]+1)}
        pair = []
        for phase in ("sft", "grpo"):
            rows = load(phase)
            pair.append(check(rows, hold, style=style))
            m, _ = metrics(style + "/" + phase, rows)
            results.append(dict(setting=m["setting"], n=m["n"], balanced_pct=round(m["macro_balanced"],3),
                                recall_pct=round(m["macro_recall"],3), FN=m["FN"], FP=m["FP"],
                                f1_pct=round(m["macro_f1"],3), invalid=m["invalid"],
                                canonical=sum(canonical(r["response"], style) for r in rows),
                                tokens=round(mean(r["tokens_incl_eos"] for r in rows), 3)))
        for uid, x in pair[0].items():
            y = pair[1][uid]
            if x["response"] != y["response"]:
                changed.append(dict(style=style, image=uid, truth=x["correct_answer"],
                                    before=x["gpt_answer"], after=y["gpt_answer"],
                                    sft=x["response"], grpo=y["response"]))
        logs = [r for r in load("trainer_state")["log_history"] if "grad_norm" in r]
        groups = [json.loads(line) for line in read(folder/"groups.jsonl").splitlines()]
        require(len(logs) == len(groups) == args["steps"], style)
        cohorts.append(([r["uid"] for r in hold], [g["uid"] for g in groups]))
        for i, (g, log) in enumerate(zip(groups, logs), 1):
            row = pool[g["uid"]]
            label = row["label"]
            texts = g["outputs"]
            require(g["step"] == log["step"] == i and g["label"] == label and len(texts)==args["group"], g["uid"])
            scores = [reward(t, label, args["reward_mode"], style) for t in texts]
            alt = [grounded(t, label, style, row["target"]) for t in texts]
            adv = [(s-mean(scores))/(stdev(scores)+1e-4) for s in scores]
            require(scores == g["rewards"] and isclose(mean(scores), log["reward"], abs_tol=1e-5)
                    and isclose(stdev(scores), log["reward_std"], abs_tol=1e-5)
                    and all(isclose(x,y,abs_tol=1e-6) for x,y in zip(adv,g["advantages"],strict=True)), style)
            diagnostics.append(dict(style=style, step=i, uid=row["uid"], label=label,
                                    original_std=round(stdev(scores),5), grounded_std=round(stdev(alt),5),
                                    grad_norm=log["grad_norm"], distinct_texts=len(set(texts))))
        print(style, [sum(r[k]>0 for r in diagnostics if r["style"]==style)
                      for k in ("original_std","grounded_std","grad_norm")])
    require(cohorts[0] == cohorts[1] == cohorts[2], "Different samples")
    for name, rows in zip(("scores","changes","replay"), (results,changed,diagnostics)):
        csvfile(ROOT/"pilot"/(name+".csv"), rows)


if __name__ == "__main__":
    audit()
