#!/usr/bin/env python3
"""Regenerate the demo constants embedded in the two marimo notebooks.

Run with the ``sjtu`` conda environment (needs Pillow for thumbnails):

    python -I make_demo_assets.py

It reads the finished artifacts under ``../../deliverables/`` and, when the
MPDD source images are present, embeds three small JPEG thumbnails as data
URIs.  The notebooks stay self-contained so the WASM export works offline.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
DELIVERABLES = PROJECT / "deliverables"
SOURCE = PROJECT / "work" / "data" / "source" / "mpdd"

SETTINGS = [
    ("base-direct-262k", "基座 / 直接提示"),
    ("base-reasoning", "基座 / 推理提示"),
    ("ft-direct-direct", "直接答案 / 直接提示"),
    ("ft-direct-reasoning", "直接答案 / 推理提示"),
    ("ft-cot-generic-direct", "通用 CoT / 直接提示"),
    ("ft-cot-generic-reasoning", "通用 CoT / 推理提示"),
    ("ft-cot-prior-direct", "缺陷先验 CoT / 直接提示"),
    ("ft-cot-prior-reasoning", "缺陷先验 CoT / 推理提示"),
]
CLASSES = ("bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes")


def thumb(rel: str, overlay: str | None = None) -> str:
    from PIL import Image

    image = Image.open(SOURCE / rel).convert("RGB")
    image.thumbnail((144, 144))
    if overlay:
        mask = Image.open(SOURCE / overlay).convert("L").resize(image.size)
        red = Image.new("RGB", image.size, (200, 40, 40))
        image = Image.composite(Image.blend(image, red, 0.45), image, mask.point(lambda v: 255 if v > 10 else 0))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_data() -> dict:
    split = json.loads((DELIVERABLES / "vqa_v2" / "splits.json").read_text(encoding="utf-8"))
    train_good = Counter(p.split("/")[0] for p in split["train_good"])
    holdout_good = Counter(p.split("/")[0] for p in split["holdout_good"])
    abnormal_holdout = Counter()
    abnormal_train = Counter()
    for key, group in split["defect_groups"].items():
        cls = key.split("/")[0]
        abnormal_holdout[cls] += len(group["holdout"])
        abnormal_train[cls] += len(group["train"])

    class_counts = {
        cls: {
            "train_good": train_good[cls],
            "holdout_good": holdout_good[cls],
            "abnormal_train": abnormal_train[cls],
            "abnormal_holdout": abnormal_holdout[cls],
        }
        for cls in CLASSES
    }
    split_counts = {
        "train_good": sum(train_good.values()),
        "holdout_good": sum(holdout_good.values()),
        "abnormal_total": sum(abnormal_train.values()) + sum(abnormal_holdout.values()),
        "abnormal_train": sum(abnormal_train.values()),
        "abnormal_holdout": sum(abnormal_holdout.values()),
        "seed": split["seed"],
        "defect_train_fraction": split["defect_train_fraction"],
    }

    accuracy = {}
    errors = {}
    for key, label in SETTINGS:
        rows = {}
        avg = strict = None
        with (DELIVERABLES / "results" / key / "accuracy.csv").open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["class"] == "Average":
                    avg = round(float(row["Anomaly Detection"]), 2)
                    strict = round(float(row["strict_format_accuracy"]), 2) if row["strict_format_accuracy"] else None
                else:
                    rows[row["class"]] = {
                        "n": int(row["normal_n"]),
                        "a": int(row["abnormal_n"]),
                        "na": round(float(row["normal_accuracy"]), 1),
                        "aa": round(float(row["abnormal_accuracy"]), 1),
                        "anom": round(float(row["Anomaly Detection"]), 2),
                        "strict": round(float(row["strict_format_accuracy"]), 2)
                        if row["strict_format_accuracy"] else None,
                    }
        accuracy[key] = {"label": label, "average": avg, "strict": strict, "classes": rows}

        records = json.loads((DELIVERABLES / "results" / key / "answers.json").read_text(encoding="utf-8"))
        fp = sum(1 for r in records if r["normal"] and r["gpt_answer"] and r["gpt_answer"] != r["correct_answer"])
        fn = sum(1 for r in records if not r["normal"] and r["gpt_answer"] and r["gpt_answer"] != r["correct_answer"])
        unparsed = sum(1 for r in records if r["gpt_answer"] is None)
        errors[key] = {"label": label, "fp": fp, "fn": fn, "unparsed": unparsed}

    thumbs = {}
    if SOURCE.is_dir():
        try:
            thumbs = {
                "normal": thumb("bracket_brown/train_good/000.png"),
                "defect": thumb("bracket_brown/test/bend_and_parts_mismatch/013.png"),
                "overlay": thumb(
                    "bracket_brown/test/bend_and_parts_mismatch/013.png",
                    "bracket_brown/ground_truth/bend_and_parts_mismatch/013_mask.png",
                ),
            }
        except (OSError, ValueError) as exc:
            print(f"warning: thumbnails not generated: {exc}", file=sys.stderr)
    return {
        "THUMBS": thumbs,
        "CLASS_COUNTS": class_counts,
        "SPLIT_COUNTS": split_counts,
        "ACCURACY": accuracy,
        "ERRORS": errors,
    }


def block(data: dict) -> str:
    lines = []
    for name in ("THUMBS", "CLASS_COUNTS", "SPLIT_COUNTS", "ACCURACY", "ERRORS"):
        lines.append(f"{name} = {json.dumps(data[name], ensure_ascii=False, indent=1)}")
    return "\n".join(lines)


def inject(path: Path, data: dict) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"# >>> DEMO DATA.*?# <<< DEMO DATA", re.S)
    if not pattern.search(text):
        raise SystemExit(f"markers not found in {path}")
    replacement = "# >>> DEMO DATA (generated by make_demo_assets.py)\n" + block(data) + "\n# <<< DEMO DATA"
    path.write_text(pattern.sub(replacement, text), encoding="utf-8")
    print(f"updated {path.name}")


def main() -> int:
    data = build_data()
    for name in ("01_data_and_split.py", "03_eval_and_error.py"):
        inject(HERE / name, data)
    print("demo data:", {k: len(v) for k, v in data.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
