"""Install the three verified lora-v1.0 adapters from local release archives."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import math
import statistics
from zipfile import ZipFile
from mpdd import grounded, ROOT, STYLES, read, reward, save, make_rows

URL = "https://github.com/Totheinfinity66y/mpdd-qwen3vl-qc/releases/tag/lora-v1.0"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
# Values taken from the GitHub lora-v1.0 release body and its SHA256SUMS.txt.
HASHES = {
    "direct": ("cea16639da7291debb4ba7b97d0c0d3d4117fb436044b7c78121545f36a0154b",
               "1bfaf144b3d96a88915744576ec9a230e1c251f1e144a5e27324a80ceb25dcca"),
    "cot_generic": ("8aa71e98b41b025a455bc51f313bed4d545f97091a085dd6d3791dac55545374",
                    "5bdb790f93a860dc8eab44413f01eb514b5e2183d5595cbc545cabd362abc479"),
    "cot_prior": ("e95573f56c04ee43025695690c41ce7600beb84b5051cc2de755eaa5b0aedae5",
                  "3013c062e171ff926f20079dbc6541a51ff77abe2abdbe90670990301acf0cf9")
}
FILES = ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
         "chat_template.jinja", "tokenizer_config.json", "processor_config.json")


def install(archives, dest, style):
    archive = archives / f"lora-{style}.zip"
    folder = dest / style
    expected_zip, expected_model = HASHES[style]
    if sha256(archive.read_bytes()).hexdigest() != expected_zip:
        raise ValueError(f"SHA-256 mismatch: {archive}")
    with ZipFile(archive) as z:
        for item in FILES:
            data = z.read(f"lora-{style}/{item}")
            if item == "adapter_model.safetensors" and sha256(data).hexdigest() != expected_model:
                raise ValueError(f"Weight SHA-256 mismatch: {style}")
            if item == "adapter_config.json":
                cfg = json.loads(data)
                if cfg["base_model_name_or_path"] != "Qwen/Qwen3-VL-4B-Instruct" or cfg["r"] != 16:
                    raise ValueError(f"Unexpected LoRA config: {style}")
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / item
            if path.exists():
                if path.read_bytes() != data:
                    raise FileExistsError(f"Refusing to overwrite differing file {path}")
            else:
                with path.open("xb") as f:
                    f.write(data)
    print(f"Verified {style} / {expected_model}")


def verify_run(path, source, style):
    """Cross-check on-policy rewards, logged gradients and saved LoRA changes."""
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    config = json.loads(read(path / "experiment.json"))
    args = config["args"]
    initial = source / "adapter_model.safetensors"
    updated = path / "grpo_adapter/adapter_model.safetensors"
    if (args["style"] != style or config.get("input_lora_sha256") != HASHES[style][1]
            or sha256(initial.read_bytes()).hexdigest() != HASHES[style][1]):
        raise ValueError("Unexpected input adapter")
    logs = json.loads(read(path / "grpo_log.json"))
    steps = {r["step"]:r for r in logs if "grad_norm" in r}
    groups = [json.loads(line) for line in read(path / "groups.jsonl").splitlines()]
    gold = {r["uid"]:r for r in make_rows(args["seed"], style)[0]}
    if len(groups) != args["steps"] or len(steps) != len(groups):
        raise ValueError("Missing optimizer steps")
    for i, row in enumerate(groups, 1):
        item = gold[row["uid"]]
        label = item["label"]
        scores = [(grounded(t, label, style, item["target"]) if args["reward_mode"] == "grounded"
                   else reward(t, label, args["reward_mode"], style)) for t in row["outputs"]]
        if (row["step"] != i or label != row["label"] or len(scores) != args["group"]
                or row["rewards"] != scores
                or abs(steps[i]["reward"] - statistics.mean(scores)) > 1e-5
                or abs(steps[i]["reward_std"] - statistics.stdev(scores)) > 1e-5):
            raise ValueError(f"Mismatch with TRL logs in group {i}")
    total, changed, squared = 0, 0, 0.0
    with safe_open(str(initial),framework="pt") as a, safe_open(str(updated),framework="pt") as b:
        if set(a.keys()) != set(b.keys()):
            raise ValueError("Adapter tensor names differ")
        for k in a.keys():
            x, y = a.get_tensor(k), b.get_tensor(k)
            # The trainer casts NF4 adapter weights to BF16 before its first step.
            d = (x.to(y.dtype).float() - y.float()).square().sum().item()
            changed += int(d > 0)
            squared += d
            total += x.numel()
    summary = json.loads(read(path / "updates.json"))
    if not changed or not math.isclose(math.sqrt(squared), summary["lora_delta_l2"], rel_tol=1e-5):
        raise ValueError("Saved weights disagree with the logged update")
    result = dict(style=style, source=URL, revision=REVISION, input_sha256=HASHES[style][1],
                  output_sha256=sha256(updated.read_bytes()).hexdigest(), parameter_count=total,
                  changed_tensors=changed, update_norm=math.sqrt(squared), verified_groups=len(groups),
                  nonzero_gradient_steps=sum(x["grad_norm"]>0 for x in steps.values()))
    save(path / "verification.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Folder containing the three lora-*.zip files")
    parser.add_argument("--dest", type=Path, default=ROOT / "adapters")
    parser.add_argument("--styles", nargs="+", choices=STYLES, default=STYLES)
    parser.add_argument("--runs", type=Path, help="Optional runs from series.py to audit")
    args = parser.parse_args()
    for style in args.styles:
        install(args.archives, args.dest, style)
        if args.runs:
            verify_run(args.runs/style, args.dest/style, style)
