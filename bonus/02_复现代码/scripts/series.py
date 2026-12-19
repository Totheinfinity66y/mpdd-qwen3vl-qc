"""Run independent SFT -> GRPO pairs sequentially on one GPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from mpdd import DATA, ROOT, STYLES, audit_images, make_rows, read, save
from report import csvfile, compare


def inspect_adapters(root, styles):
    from safetensors import safe_open
    found = {}
    for key in styles:
        path = root / key
        cfg = json.loads(read(path / "adapter_config.json"))
        weights = path / "adapter_model.safetensors"
        if cfg.get("peft_type") != "LORA":
            raise ValueError(f"{path}: expected a PEFT LoRA directory")
        with safe_open(str(weights), framework="pt", device="cpu") as f:
            keys = f.keys()
            if not (any("lora_A" in k for k in keys) and any("lora_B" in k for k in keys)):
                raise ValueError(f"{path}: missing LoRA tensors")
            if any("visual" in k for k in keys):
                raise ValueError(f"{path}: expected a frozen vision encoder")
        sha = hashlib.sha256(weights.read_bytes()).hexdigest()
        if any(x["sha256"] == sha for x in found.values()):
            raise ValueError(f"{path}: duplicate weights across variants")
        found[key] = {"sha256": sha, "rank": cfg.get("r"), "tensors": len(keys)}
    return found


def diagnostics(folder):
    updates = json.loads(read(folder / "updates.json"))
    logs = json.loads(read(folder / "grpo_log.json"))
    steps = [x for x in logs if "completions/clipped_ratio" in x]
    if not steps:
        raise ValueError(f"No generation logs in {folder}")
    clipped = sum(x["completions/clipped_ratio"] for x in steps)/len(steps)
    return {"variant":folder.name, "groups":updates["groups"],
            "mixed_decision_groups":updates["different_decisions"],
            "nonzero_gradient_steps":updates["nonzero_grad_steps"], "clipped_pct":round(clipped*100,2),
            "adapter_delta_l2":round(updates["lora_delta_l2"],6),
            "training_seconds":round(logs[-1]["train_runtime"],2),
            "peak_memory_gib":round(updates["peak_allocated_gib"],2)}


def summarize(root, styles, *, recompute=True):
    output = []
    reference = None
    for style in styles:
        folder = root / style
        cfg = json.loads(read(folder / "experiment.json"))["args"]
        if cfg.get("style","direct") != style:
            raise ValueError(f"Check --style of {folder}")
        rows = json.loads(read(folder / "eval_manifest.json"))
        sampled = [json.loads(line)["uid"] for line in read(folder/"groups.jsonl").splitlines()]
        conditions = ([(r["uid"],r["reference"],r["label"]) for r in rows],sampled,
                      [cfg[k] for k in ("model","side","nf4","seed","group","steps","reward_mode",
                                       "rl_lr","temperature","beta","rl_per_cell")])
        if reference is not None and reference != conditions:
            raise ValueError("Experiments do not share the same images or training settings")
        reference = conditions
        if recompute:
            compare(folder)
        updates = json.loads(read(folder / "updates.json"))
        items = list(csv.DictReader(read(folder / "summary.csv").lstrip("\ufeff").splitlines()))
        before, after = items[:2]
        diff = float(after["macro_balanced"]) - float(before["macro_balanced"])
        for r in [before,after]:
            output.append({"variant":style,"phase":r["setting"],"n":r["n"],
                           "macro_balanced_accuracy_pct":round(float(r["macro_balanced"]),3),
                           "delta_vs_sft_pp":round(diff,3) if r is after else "",
                           "macro_recall_pct":round(float(r["macro_recall"]),2),
                           "macro_f1_pct":round(float(r["macro_f1"]),2),
                           "false_negatives":r["FN"],"false_positives":r["FP"],"invalid":r["invalid"],
                           "canonical_pct":round(float(r["canonical_pct"]),2),
                           "mean_tokens_including_eos":round(float(r["avg_tokens_incl_eos"]),2),
                           "nonzero_gradient_steps":updates["nonzero_grad_steps"] if r is after else ""})
    csvfile(root/"comparison.csv", output)
    csvfile(root/"diagnostics.csv", [diagnostics(root/s) for s in styles])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["weights","check","smoke","train","report"])
    p.add_argument("--styles", choices=STYLES, nargs="+", default=list(STYLES))
    p.add_argument("--adapters", type=Path, default=ROOT / "adapters")
    p.add_argument("--model", type=Path, default=ROOT / "models/Qwen3-VL-4B-Instruct")
    p.add_argument("--images", type=Path, default=DATA / "raw/mpdd")
    p.add_argument("--out", type=Path)
    p.add_argument("--side", type=int, default=512)
    p.add_argument("--steps", type=int)
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--temperature", type=float, default=1.1)
    p.add_argument("--cot-max-new", type=int, default=128, help="Training response limit for reasoning models")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reward-mode", choices=["combined","label","grounded"], default="combined")
    a = p.parse_args()
    if len(set(a.styles)) != len(a.styles):
        p.error("Each style can appear only once")
    if a.action not in ("check","weights") and not a.out:
        p.error("Provide --out")
    if a.action == "report":
        summarize(a.out, a.styles)
        return
    adapters = inspect_adapters(a.adapters, a.styles)
    if a.action == "weights":
        print("Adapter files", adapters)
        return
    if not (a.model / "config.json").is_file() or not list(a.model.glob("*.safetensors")):
        p.error(f"Missing base model in {a.model}")
    index = a.model / "model.safetensors.index.json"
    if index.exists():
        for part in set(json.loads(read(index))["weight_map"].values()):
            if not (a.model / part).is_file():
                p.error(f"Missing model shard {part}")
    audit = audit_images(a.images, *make_rows(a.seed))
    for style in a.styles:
        make_rows(a.seed, style)
    print("Input checks", adapters, audit, flush=True)
    if a.action == "check":
        return
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        p.error("Use a fresh --out to keep your other runs intact")
    save(a.out / "adapters.json", adapters)
    smoke = a.action == "smoke"
    failed = []
    progress = []
    for style in a.styles:
        folder = a.out / style
        cmd = [sys.executable, "-u", str(ROOT / "scripts/run.py"), "grpo", "--style",style,
               "--adapter",str(a.adapters / style),"--model",str(a.model),"--images",str(a.images),
               "--out",str(folder),"--steps",str(a.steps or (6 if smoke else 96)),
               "--max-new","12" if style == "direct" else str(a.cot_max_new),
               "--eval-max-new", "128" if style == "direct" else "256",
               "--group",str(a.group),"--micro",str(a.micro),"--side",str(a.side),
               "--temperature",str(a.temperature),"--seed",str(a.seed),"--checkpointing",
               "--reward-mode",a.reward_mode]
        if a.nf4:
            cmd.append("--nf4")
        if smoke:
            cmd.append("--skip-eval")
        print("Starting", style, flush=True)
        result = subprocess.run(cmd)
        if (folder / "updates.json").is_file():
            progress.append(diagnostics(folder))
            csvfile(a.out/"diagnostics.csv", progress)
            print(progress[-1], flush=True)
        if result.returncode:
            # Keep training the other style if a confident policy gave no useful signal.
            if (folder / "updates.json").is_file() and not json.loads(read(folder / "updates.json"))["nonzero_grad_steps"]:
                failed.append(style)
                continue
            raise SystemExit(result.returncode)
        if not smoke:
            compare(folder)
    if failed:
        raise SystemExit(f"No effective update for {failed}. Inspect groups.jsonl before training.")
    if not smoke:
        summarize(a.out, a.styles, recompute=False)


if __name__ == "__main__":
    main()
