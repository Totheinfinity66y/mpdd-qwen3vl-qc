#!/usr/bin/env python3
"""best-of-G demo for the MPDD VQA task (inference-time reranking).

This is NOT GRPO: it samples G answers per question, scores them with the
rule-based rewards in ``reward.py``, and keeps the highest-scoring one.  The
model is never updated.

Example (16 GB GPU, direct prompt):
    python -I best_of_g.py \
      --model-path <merged-model> --data-path <mpdd-root> \
      --json-path <mpdd_test_holdout.json> --output-dir <new-dir> \
      --limit 30 --G 4 --max-pixels 262144 --max-new-tokens 32

Requires: torch, transformers, qwen-vl-utils, Pillow.  The script refuses to
overwrite an existing output directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import reward  # noqa: E402  (local module)

CLASSES = ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")


def parts(path: str):
    return Path(str(path).replace("\\", "/")).parts


def classify(path: str) -> str:
    hits = [p for p in parts(path) if p in CLASSES]
    if len(hits) != 1:
        raise ValueError(f"cannot classify {path}")
    return hits[0]


def is_normal(path: str) -> bool:
    p = parts(path)
    return "test_good" in p or any(p[i : i + 2] == ("test", "good") for i in range(len(p) - 1))


def make_messages(templates, query, cls, question, desc, prompt_style):
    if prompt_style == "direct":
        prefix = "Answer with the option's letter from the given choices directly! "
    else:
        prefix = (
            "Think step by step, then end with Answer: followed by the option letter "
            "and a period (for example, Answer: A.). "
        )
    content = [{"type": "text", "text": prefix}]
    content.append(
        {
            "type": "text",
            "text": f"Following is/are {len(templates)} image of normal sample, which can be used as a "
            "template to compare the image being queried.",
        }
    )
    content.extend({"type": "image", "image": str(p)} for p in templates)
    content += [
        {"type": "text", "text": "Following is the query image: "},
        {"type": "image", "image": str(query)},
        {
            "type": "text",
            "text": f"Must carefully check for defects in query image. Following is possible decfect "
            f"description of the {cls}",
        },
        {"type": "text", "text": desc[cls]},
        {"type": "text", "text": "Following is the question list: "},
        question,
    ]
    return [{"role": "user", "content": content}]


def question_text(entry) -> str:
    qa = entry["conversation"][0]
    options = qa["Options"]
    mapped = {chr(65 + i): v for i, v in enumerate(options.values())}
    return f"Question 1: {qa['Question']} \n" + "".join(f"{k}. {v}\n" for k, v in mapped.items())


def select(entries, limit: int, seed: int):
    """Round-robin over (class, normal) so every bucket is represented."""
    buckets = {}
    for image, entry in entries.items():
        buckets.setdefault((classify(image), is_normal(image)), []).append((image, entry))
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = sorted(buckets)
    selected = []
    while len(selected) < limit and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(selected) < limit:
                selected.append(buckets[key].pop())
    return selected


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else None


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True, help="merged full model (not a LoRA adapter)")
    p.add_argument("--data-path", required=True, help="MPDD image root")
    p.add_argument("--json-path", required=True, help="mpdd_test_holdout.json")
    p.add_argument("--output-dir", required=True, help="new directory")
    p.add_argument("--limit", type=int, default=30, help="number of questions")
    p.add_argument("--G", type=int, default=4, help="samples per question")
    p.add_argument("--max-pixels", type=int, default=262144)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--prompt-style", choices=("direct", "reasoning"), default="direct")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--w-format", type=float, default=0.2)
    p.add_argument("--w-correct", type=float, default=1.0)
    p.add_argument("--w-reason", type=float, default=0.2)
    p.add_argument("--w-length", type=float, default=-0.001)
    a = p.parse_args(argv)

    if a.G < 1 or a.limit < 1 or a.max_pixels < 1 or a.max_new_tokens < 1:
        p.error("limit, G, pixels and tokens must be positive")
    if a.temperature <= 0:
        p.error("temperature must be > 0 for sampling")

    model_path = Path(a.model_path).resolve()
    data_path = Path(a.data_path).resolve()
    json_path = Path(a.json_path).resolve()
    output = Path(a.output_dir).resolve()
    if (model_path / "adapter_config.json").exists():
        p.error("model-path points to a LoRA adapter; merge it first")
    for path in (model_path, data_path, json_path):
        if not path.exists():
            p.error(f"missing path: {path}")
    if output.exists():
        p.error(f"output-dir already exists; use a new directory: {output}")

    entries = json.loads(json_path.read_text(encoding="utf-8"))
    desc_path = HERE / "defect_descriptions.json"
    desc = json.loads(desc_path.read_text(encoding="utf-8"))
    selected = select(entries, a.limit, a.seed)

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    if not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path), torch_dtype="auto", attn_implementation="sdpa",
        device_map="auto", local_files_only=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        str(model_path), min_pixels=min(64 * 28 * 28, a.max_pixels),
        max_pixels=a.max_pixels, local_files_only=True,
    )

    output.mkdir(parents=True)
    records = []
    summary_rows = []
    for index, (image, entry) in enumerate(selected, 1):
        cls = classify(image)
        normal = is_normal(image)
        qa = entry["conversation"][0]
        label = chr(65 + list(qa["Options"]).index(qa["Answer"]))
        options = tuple(chr(65 + i) for i in range(len(qa["Options"])))
        template_rel = entry.get("similar_templates") or entry.get("random_templates") or []
        templates = [data_path / Path(str(x).replace("\\", "/")) for x in template_rel]
        query = data_path / Path(str(image).replace("\\", "/"))
        for path in [query, *templates]:
            if not path.is_file():
                raise FileNotFoundError(path)
        text = question_text(entry)
        messages = make_messages(templates, query, cls, text, desc, a.prompt_style)
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, add_vision_id=True
        )
        images, videos = process_vision_info(messages)
        inputs = processor(text=[rendered], images=images, videos=videos, padding=True, return_tensors="pt").to("cuda")

        samples = []
        for g in range(a.G):
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=a.max_new_tokens, do_sample=True,
                    temperature=a.temperature, top_p=a.top_p,
                )
            response = processor.batch_decode(
                [generated[0][len(inputs.input_ids[0]):]], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            scored = reward.score(
                response, label, a.prompt_style, options,
                w_format=a.w_format, w_correct=a.w_correct,
                w_reason=a.w_reason, w_length=a.w_length,
            )
            samples.append({"response": response, "reward": scored})
        best_index = max(range(len(samples)), key=lambda i: samples[i]["reward"]["total"])
        best = samples[best_index]
        rec = {
            "image": image, "class": cls, "normal": normal, "label": label,
            "templates": [str(x) for x in templates], "question": text,
            "samples": samples,
            "best_index": best_index,
            "g1_correct": samples[0]["reward"]["correct_flag"],
            "best_correct": best["reward"]["correct_flag"],
            "oracle_correct": any(s["reward"]["correct_flag"] for s in samples),
        }
        records.append(rec)
        summary_rows.append(
            {
                "image": image, "class": cls, "label": label,
                "g1_answer": samples[0]["reward"].get("answer"),
                "best_answer": best["reward"].get("answer"),
                "g1_correct": int(rec["g1_correct"]),
                "best_correct": int(rec["best_correct"]),
                "oracle_pass": int(rec["oracle_correct"]),
                "best_reward": round(best["reward"]["total"], 4),
                "all_rewards": " ".join(f"{s['reward']['total']:.3f}" for s in samples),
            }
        )
        write_json(output / "best_of_g.json", records)
        print(
            f"{index}/{len(selected)} {image}: g1={samples[0]['reward'].get('answer')} "
            f"best={best['reward'].get('answer')} label={label} "
            f"reward={best['reward']['total']:.3f}",
            flush=True,
        )

    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    n = len(records)
    all_samples = [s for r in records for s in r["samples"]]
    rewards = [s["reward"]["total"] for s in all_samples]
    correct = [1.0 if s["reward"]["correct_flag"] else 0.0 for s in all_samples]
    metrics = {
        "questions": n,
        "G": a.G,
        "g1_accuracy": sum(r["g1_correct"] for r in records) / n,
        "best_accuracy": sum(r["best_correct"] for r in records) / n,
        "oracle_pass_at_G": sum(r["oracle_correct"] for r in records) / n,
        "format_rate": sum(s["reward"]["format"] > 0 for s in all_samples) / len(all_samples),
        "mean_reward": sum(rewards) / len(rewards),
        "reward_correct_pearson": pearson(rewards, correct),
        "arguments": vars(a),
        "note": "best-of-G is inference-time reranking, not GRPO; oracle pass@G is an upper bound.",
    }
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
