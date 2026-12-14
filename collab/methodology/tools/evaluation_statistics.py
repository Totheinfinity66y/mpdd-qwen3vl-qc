"""Recompute evaluation counts, Wilson intervals, and stratified bootstrap intervals.

Run from any directory with the project's sjtu Python in isolated mode:
    python -I evaluation_statistics.py
The formal eight settings are read from deliverables/results. The early
base-direct run (1003520 pixels) is intentionally excluded.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "deliverables" / "results"
CLASSES = (
    "bracket_black",
    "bracket_brown",
    "bracket_white",
    "connector",
    "metal_plate",
    "tubes",
)
SETTINGS = (
    ("base-direct-262k", "基座 / 直接"),
    ("base-reasoning", "基座 / 推理"),
    ("ft-direct-direct", "直接答案 / 直接"),
    ("ft-direct-reasoning", "直接答案 / 推理"),
    ("ft-cot-generic-direct", "通用 CoT / 直接"),
    ("ft-cot-generic-reasoning", "通用 CoT / 推理"),
    ("ft-cot-prior-direct", "缺陷先验 CoT / 直接"),
    ("ft-cot-prior-reasoning", "缺陷先验 CoT / 推理"),
)
Z95 = 1.959963984540054
N_BOOT = 100_000
SEED = 20261214


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, returned in percent."""
    p = k / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return 100.0 * (center - half), 100.0 * (center + half)


def load_setting(name: str) -> tuple[list[dict], dict, dict[str, dict]]:
    folder = RESULTS / name
    records = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    with (folder / "accuracy.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["class"]: row for row in csv.DictReader(handle)}
    assert len(records) == 291
    assert len({r["image"] for r in records}) == 291
    assert all(r["question_type"] == "Anomaly Detection" for r in records)
    assert all(set(r["question"]["options"]) == {"A", "B"} for r in records)
    assert all(r["correct_answer"] == ("B" if r["normal"] else "A") for r in records)
    return records, metadata, rows


def summarize(records: list[dict]) -> dict:
    by_class = {}
    for cls in CLASSES:
        subset = [r for r in records if r["class"] == cls]
        groups = {}
        for label, is_normal in (("normal", True), ("abnormal", False)):
            group = [r for r in subset if r["normal"] == is_normal]
            correct = sum(r["gpt_answer"] == r["correct_answer"] for r in group)
            strict_correct = sum(
                r["gpt_answer"] == r["correct_answer"] and r["format_valid"] for r in group
            )
            groups[label] = {
                "n": len(group),
                "correct": correct,
                "strict_correct": strict_correct,
                "accuracy": 100.0 * correct / len(group),
                "wilson95": wilson(correct, len(group)),
            }
        ba = 0.5 * (groups["normal"]["accuracy"] + groups["abnormal"]["accuracy"])
        strict_ba = 50.0 * (
            groups["normal"]["strict_correct"] / groups["normal"]["n"]
            + groups["abnormal"]["strict_correct"] / groups["abnormal"]["n"]
        )
        by_class[cls] = {**groups, "balanced_accuracy": ba, "strict_balanced": strict_ba}

    normal = [r for r in records if r["normal"]]
    abnormal = [r for r in records if not r["normal"]]
    fp = sum(r["gpt_answer"] == "A" for r in normal)
    fn = sum(r["gpt_answer"] == "B" for r in abnormal)
    unparsed = [r for r in records if r["gpt_answer"] is None]
    valid = sum(r["format_valid"] for r in records)
    return {
        "by_class": by_class,
        "normal_correct": sum(r["gpt_answer"] == r["correct_answer"] for r in normal),
        "abnormal_correct": sum(r["gpt_answer"] == r["correct_answer"] for r in abnormal),
        "normal_n": len(normal),
        "abnormal_n": len(abnormal),
        "fp": fp,
        "fn": fn,
        "unparsed": len(unparsed),
        "unparsed_normal": sum(r["normal"] for r in unparsed),
        "unparsed_abnormal": sum(not r["normal"] for r in unparsed),
        "format_valid": valid,
        "invalid_format": len(records) - valid,
        "direct_valid": sum(r["direct_format_valid"] for r in records),
        "reasoning_valid": sum(r["reasoning_format_valid"] for r in records),
        "correct_but_invalid_format": sum(
            r["gpt_answer"] == r["correct_answer"] and not r["format_valid"] for r in records
        ),
        "macro": sum(v["balanced_accuracy"] for v in by_class.values()) / 6.0,
        "strict_macro": sum(v["strict_balanced"] for v in by_class.values()) / 6.0,
    }


def stratum_arrays(records: list[dict]) -> dict[tuple[str, bool], np.ndarray]:
    """Correctness vectors indexed by the fixed order of each class-label stratum."""
    out = {}
    for cls in CLASSES:
        for is_normal in (True, False):
            group = [r for r in records if r["class"] == cls and r["normal"] == is_normal]
            out[(cls, is_normal)] = np.array(
                [r["gpt_answer"] == r["correct_answer"] for r in group], dtype=np.float64
            )
    return out


def main() -> None:
    summaries, arrays, metadata_all = {}, {}, {}
    for name, _ in SETTINGS:
        records, metadata, rows = load_setting(name)
        summary = summarize(records)
        metadata_all[name] = metadata
        summaries[name] = summary
        arrays[name] = stratum_arrays(records)
        # Reconcile every cell with the delivered CSV before using the counts.
        for cls in CLASSES:
            expected = rows[cls]
            got = summary["by_class"][cls]
            assert abs(float(expected["Anomaly Detection"]) - got["balanced_accuracy"]) < 1e-9
            assert abs(float(expected["strict_format_accuracy"]) - got["strict_balanced"]) < 1e-9
        assert abs(float(rows["Average"]["Anomaly Detection"]) - summary["macro"]) < 1e-9
        assert abs(
            float(rows["Average"]["strict_format_accuracy"]) - summary["strict_macro"]
        ) < 1e-9
        assert metadata["arguments"]["max_pixels"] == 262144
        assert metadata["training_overlap_count"] == 0
        assert metadata["status"] == "complete"

    rng = np.random.default_rng(SEED)
    boot = {name: np.zeros(N_BOOT, dtype=np.float64) for name, _ in SETTINGS}
    for cls in CLASSES:
        class_boot = {name: np.zeros(N_BOOT) for name, _ in SETTINGS}
        for is_normal in (True, False):
            # The same image resample is applied to all settings, keeping models paired.
            arrays0 = arrays[SETTINGS[0][0]][(cls, is_normal)]
            n = len(arrays0)
            indices = rng.integers(0, n, size=(N_BOOT, n))
            for name, _ in SETTINGS:
                values = arrays[name][(cls, is_normal)]
                resampled = values[indices].mean(axis=1) * 100.0
                class_boot[name] = class_boot[name] + 0.5 * resampled
        for name, _ in SETTINGS:
            boot[name] = boot[name] + class_boot[name] / 6.0

    print("FORMAL POINT ESTIMATES AND ERRORS")
    for name, label in SETTINGS:
        s = summaries[name]
        print(
            f"{name:24s} macro={s['macro']:6.2f} strict={s['strict_macro']:6.2f} "
            f"normal_correct={s['normal_correct']}/176 abnormal_correct={s['abnormal_correct']}/115 "
            f"FP={s['fp']} FN={s['fn']} unparsed={s['unparsed']} "
            f"(normal={s['unparsed_normal']}, abnormal={s['unparsed_abnormal']}) "
            f"format_valid={s['format_valid']} direct_valid={s['direct_valid']} "
            f"reasoning_valid={s['reasoning_valid']} "
            f"correct_but_invalid={s['correct_but_invalid_format']}"
        )

    print("\nPER-CLASS BALANCED ACCURACY (%)")
    for name, _ in SETTINGS:
        s = summaries[name]
        vals = " ".join(f"{s['by_class'][c]['balanced_accuracy']:6.2f}" for c in CLASSES)
        print(f"{name:24s} {vals}")

    print("\nWILSON 95% INTERVALS FOR SELECTED PER-LABEL ACCURACIES")
    for name in ("ft-direct-direct", "ft-direct-reasoning"):
        for cls in ("connector", "bracket_brown"):
            for label in ("normal", "abnormal"):
                g = summaries[name]["by_class"][cls][label]
                lo, hi = g["wilson95"]
                print(
                    f"{name:22s} {cls:14s} {label:8s} {g['correct']:2d}/{g['n']:2d} "
                    f"{g['accuracy']:6.2f}% [{lo:6.2f}, {hi:6.2f}]"
                )

    print("\nSTRATIFIED PAIRED BOOTSTRAP 95% INTERVALS FOR MACRO (%)")
    for name, _ in SETTINGS:
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        print(f"{name:24s} {summaries[name]['macro']:6.2f} [{lo:6.2f}, {hi:6.2f}]")

    print("\nPAIRED BOOTSTRAP 95% INTERVALS FOR MACRO DIFFERENCES (PERCENTAGE POINTS)")
    for left, right in (
        ("ft-cot-prior-reasoning", "ft-cot-generic-reasoning"),
        ("ft-cot-prior-direct", "ft-cot-generic-direct"),
        ("ft-direct-direct", "ft-cot-generic-direct"),
    ):
        diff = summaries[left]["macro"] - summaries[right]["macro"]
        lo, hi = np.percentile(boot[left] - boot[right], [2.5, 97.5])
        print(f"{left} - {right}: {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\nBOOTSTRAP SETTINGS")
    print(f"N={N_BOOT}, seed={SEED}, stratified by 6 classes x 2 labels, paired across settings")


if __name__ == "__main__":
    main()
