#!/usr/bin/env python3
"""Build the six-page offline manual from site/*.md.

Usage (from anywhere):
    python -I collab/build.py            # data + html
    python -I collab/build.py --bundle   # also write collab/bundle.zip

The script only writes inside collab/.  It reads the finished experiment
artifacts from ../deliverables/ and never modifies them.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COLLAB = Path(__file__).resolve().parent
PROJECT = COLLAB.parent
DELIVERABLES = PROJECT / "deliverables"
SITE = COLLAB / "site"
DIST = COLLAB / "dist"
ASSETS = COLLAB / "assets"
DATA = ASSETS / "data"
IMG = ASSETS / "img"

CLASSES = [
    "bracket_black",
    "bracket_brown",
    "bracket_white",
    "connector",
    "metal_plate",
    "tubes",
]

# The eight report settings.  base-direct-262k is the base model reading used in
# the report's main table (71.78); base-reasoning shares the same pixel budget.
SETTINGS = [
    ("base-direct-262k", "基座 / 直接提示", "base", "direct", 262144),
    ("base-reasoning", "基座 / 推理提示", "base", "reasoning", 262144),
    ("ft-direct-direct", "直接答案 / 直接提示", "ft_direct", "direct", 262144),
    ("ft-direct-reasoning", "直接答案 / 推理提示", "ft_direct", "reasoning", 262144),
    ("ft-cot-generic-direct", "通用 CoT / 直接提示", "ft_generic", "direct", 262144),
    ("ft-cot-generic-reasoning", "通用 CoT / 推理提示", "ft_generic", "reasoning", 262144),
    ("ft-cot-prior-direct", "缺陷先验 CoT / 直接提示", "ft_prior", "direct", 262144),
    ("ft-cot-prior-reasoning", "缺陷先验 CoT / 推理提示", "ft_prior", "reasoning", 262144),
]

EXTRA_SETTINGS = [
    ("base-direct", "基座 / 直接提示（1003520 像素留档）", "base", "direct", 1003520),
]

MODELS = [
    {"key": "base", "label": "基座", "sub": "Qwen3-VL-4B-Instruct"},
    {"key": "ft_direct", "label": "微调 · 直接答案", "sub": "direct"},
    {"key": "ft_generic", "label": "微调 · 通用 CoT", "sub": "cot_generic"},
    {"key": "ft_prior", "label": "微调 · 缺陷先验 CoT", "sub": "cot_prior"},
]

PAGES = [
    ("index", "30 分钟速览", "index.md", "30 分钟速览"),
    ("handbook", "深读手册", "handbook.md", "深读手册"),
    ("reading", "文献清单", "reading.md", "分级文献清单"),
    ("reproduce", "2 小时复现", "reproduce.md", "2 小时复现"),
    ("grpo", "GRPO Bonus", "grpo.md", "GRPO Bonus"),
    ("team", "团队与提交", "team.md", "团队与提交"),
]

# Notebook / worksheet pages rendered with the same shell but without the main
# nav (they are linked from index / grpo).  The two marimo exports are produced
# separately with ``marimo export html-wasm`` and live in dist/ as well.
EXTRA_PAGES = [
    ("tutorial_04", "GRPO 奖励设计工作纸", COLLAB / "tutorial" / "04_grpo_reward.md"),
]

VRAM = {
    "card_mib": 16384,
    "measured": [
        {
            "pixels": 262144,
            "total": 14627,
            "alloc": 10687,
            "reserved": 14038,
            "label": "正式训练 / 评估采用",
        },
        {
            "pixels": 501760,
            "total": 16027,
            "alloc": 11143,
            "reserved": 15438,
            "label": "超过 15 GiB 计划线，未采用",
        },
    ],
    "training_peaks": [14627, 15237, 16154],
    "training_peak_notes": [
        "direct · 2 h 31 min",
        "cot_generic · 3 h 38 min（含 Modern Standby 拖慢）",
        "cot_prior · 3 h 04 min",
    ],
}

LORA = {
    "hidden": 2560,
    "intermediate": 9728,
    "layers": 36,
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "trainable": 33030144,
    "total_approx": 4460000000,
    "ratio_reported": 0.0074,
    "note": "报告实测：r=16、alpha=32、lora_target=all、冻结视觉塔与投影层。",
}

FORBIDDEN = [
    "file:///",
]
# Private builds can add local-path or personal-identifier checks without
# hard-coding them here:
#   MANUAL_PRIVATE_NEEDLES="value1;value2" python -I build.py
FORBIDDEN += [s for s in os.environ.get("MANUAL_PRIVATE_NEEDLES", "").split(";") if s]
SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?i)authorization\s*[:=]"),
]


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def read_accuracy(path: Path) -> dict:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["class"] == "Average":
                rows["_average"] = {
                    "average": float(row["Anomaly Detection"]),
                    "strict_average": _float_or_none(row.get("strict_format_accuracy")),
                }
                continue
            rows[row["class"]] = {
                "normal_n": int(row["normal_n"]),
                "abnormal_n": int(row["abnormal_n"]),
                "normal_accuracy": float(row["normal_accuracy"]),
                "abnormal_accuracy": float(row["abnormal_accuracy"]),
                "anomaly": float(row["Anomaly Detection"]),
                "strict": _float_or_none(row.get("strict_format_accuracy")),
            }
    return rows


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_accuracy() -> dict:
    settings = []
    for key, label, model, prompt, pixels in SETTINGS + EXTRA_SETTINGS:
        path = DELIVERABLES / "results" / key / "accuracy.csv"
        if not path.is_file():
            raise SystemExit(f"missing result file: {path}")
        rows = read_accuracy(path)
        avg = rows.pop("_average")
        settings.append(
            {
                "key": key,
                "label": label,
                "model": model,
                "prompt": prompt,
                "max_pixels": pixels,
                "average": round(avg["average"], 4),
                "strict_average": round(avg["strict_average"], 4) if avg["strict_average"] is not None else None,
                "classes": rows,
                "main": key in {s[0] for s in SETTINGS},
            }
        )
    return {
        "classes": CLASSES,
        "class_counts": {
            cls: {
                "normal_n": settings[0]["classes"][cls]["normal_n"],
                "abnormal_n": settings[0]["classes"][cls]["abnormal_n"],
            }
            for cls in CLASSES
        },
        "models": MODELS,
        "settings": settings,
    }


def build_samples() -> dict:
    image = "bracket_brown/test/bend_and_parts_mismatch/013.png"
    first = None
    items = []
    for key, label, model, prompt, pixels in SETTINGS:
        path = DELIVERABLES / "results" / key / "answers.json"
        if not path.is_file():
            raise SystemExit(f"missing answers file: {path}")
        by_image = {row["image"]: row for row in json.loads(path.read_text(encoding="utf-8"))}
        row = by_image.get(image)
        if row is None:
            raise SystemExit(f"{key} has no record for {image}")
        first = first or row
        items.append(
            {
                "setting": key,
                "label": label,
                "model": model,
                "prompt": prompt,
                "max_pixels": pixels,
                "response": row["response"],
                "answer": row["gpt_answer"],
                "correct": row["gpt_answer"] == row["correct_answer"],
                "format_valid": bool(row["format_valid"]),
                "chars": len(row["response"]),
            }
        )
    correct_answer = first["correct_answer"]
    options = first["question"]["options"]
    return {
        "question": {
            "image": image,
            "class": first["class"],
            "text": first["question"]["text"].strip(),
            "options": options,
            "correct": correct_answer,
            "normal": bool(first["normal"]),
        },
        "note": (
            "8 条回答来自 8 个不同评估设置（4 个模型 × 2 种提示），不是同一策略的 G 次采样。"
            "这里只演示奖励函数如何改变选择，不构成 GRPO 实验结果。"
        ),
        "items": items,
    }


def build_data() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    accuracy = build_accuracy()
    samples = build_samples()
    payloads = {
        "accuracy.json": accuracy,
        "samples.json": samples,
        "vram.json": VRAM,
        "lora.json": LORA,
    }
    for name, payload in payloads.items():
        (DATA / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    manual = {
        "accuracy": accuracy,
        "samples": samples,
        "vram": VRAM,
        "lora": LORA,
    }
    data_js = (
        "/* Generated by build.py from assets/data/*.json. Do not edit by hand. */\n"
        "window.MANUAL_DATA = "
        + json.dumps(manual, ensure_ascii=False, indent=2)
        + ";\n"
    )
    (ASSETS / "js" / "data.js").write_text(data_js, encoding="utf-8")


# --------------------------------------------------------------------------- #
# html
# --------------------------------------------------------------------------- #
def nav_html(current: str) -> str:
    links = []
    for key, label, _src, _title in PAGES:
        active = ' aria-current="page"' if key == current else ""
        links.append(
            f'<a class="nav-link{" is-active" if active else ""}" href="{key}.html"{active}>'
            f"{html.escape(label)}</a>"
        )
    return '<a class="nav-home" href="index.html" aria-label="首页">⌂</a>' + "".join(links)


def pandoc_bin() -> str:
    found = shutil.which("pandoc")
    if not found:
        raise SystemExit(
            "pandoc not found on PATH. Install pandoc 3.x or add it to PATH; "
            "the manual needs --mathml for offline formulas."
        )
    return found


PANDOC_ARGS = [
    "--from",
    "markdown+raw_html+pipe_tables+tex_math_dollars+footnotes+definition_lists+task_lists+fenced_divs",
    "--to",
    "html5",
    "--mathml",
    "--wrap=none",
]


def run_pandoc(extra: list[str], source: Path) -> str:
    cmd = [pandoc_bin(), *PANDOC_ARGS, *extra, str(source)]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise SystemExit(f"pandoc failed for {source.name}:\n{done.stderr}")
    return done.stdout


def extract_toc(fragment: str) -> str:
    match = re.search(r'<nav id="TOC".*?</nav>', fragment, re.S)
    return match.group(0) if match else ""


def build_pages() -> None:
    template = (COLLAB / "templates" / "page.html").read_text(encoding="utf-8")
    DIST.mkdir(parents=True, exist_ok=True)
    built = []
    for key, label, filename, title in PAGES:
        source = SITE / filename
        if not source.is_file():
            raise SystemExit(f"missing page source: {source}")
        body = run_pandoc([], source)
        toc_source = run_pandoc(["--toc", "--toc-depth=3", "-s"], source)
        toc = extract_toc(toc_source)
        page = (
            template.replace("%%TITLE%%", html.escape(title))
            .replace("%%PAGE%%", key)
            .replace("%%NAV%%", nav_html(key))
            .replace("%%TOC%%", toc or '<p class="toc-empty">本页无小节。</p>')
            .replace("%%BODY%%", body)
        )
        out = DIST / f"{key}.html"
        out.write_text(page, encoding="utf-8")
        built.append(out)
    # keep index.html first for human readers of the directory
    print("built: " + ", ".join(p.name for p in built))


def build_extra_pages() -> None:
    template = (COLLAB / "templates" / "page.html").read_text(encoding="utf-8")
    built = []
    for key, title, source in EXTRA_PAGES:
        if not source.is_file():
            raise SystemExit(f"missing extra page source: {source}")
        body = run_pandoc([], source)
        toc = extract_toc(run_pandoc(["--toc", "--toc-depth=3", "-s"], source))
        nav = (
            '<a class="nav-home" href="index.html" aria-label="首页">⌂</a>'
            '<a class="nav-link" href="grpo.html">← GRPO Bonus</a>'
        )
        page = (
            template.replace("%%TITLE%%", html.escape(title))
            .replace("%%PAGE%%", key)
            .replace("%%NAV%%", nav)
            .replace("%%TOC%%", toc or '<p class="toc-empty">本页无小节。</p>')
            .replace("%%BODY%%", body)
        )
        out = DIST / f"{key}.html"
        out.write_text(page, encoding="utf-8")
        built.append(out)
    print("built: " + ", ".join(p.name for p in built))


def copy_assets() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    for name in ("accuracy_matrix.png", "loss_curves.png", "per_class_direct.png"):
        source = DELIVERABLES / "figures" / name
        if not source.is_file():
            raise SystemExit(f"missing figure: {source}")
        shutil.copy2(source, IMG / name)
    for extra in ("pipeline.svg", "grpo_loop.svg"):
        if not (IMG / extra).is_file():
            print(f"warning: {IMG / extra} is missing (authored asset)")


# --------------------------------------------------------------------------- #
# checks / bundle
# --------------------------------------------------------------------------- #
def check_leaks() -> None:
    problems = []
    targets = (
        list(DIST.glob("*.html"))
        + list(ASSETS.rglob("*.js"))
        + list(ASSETS.rglob("*.json"))
        + [COLLAB / "README.md"]
        + list((COLLAB / "tutorial").glob("*.md"))
        + list((COLLAB / "tutorial").glob("*.py"))
        + list((COLLAB / "team").rglob("*.md"))
    )
    for path in targets:
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in FORBIDDEN:
            if needle in text:
                problems.append(f"{path.relative_to(COLLAB)}: found {needle!r}")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                problems.append(f"{path.relative_to(COLLAB)}: matched {pattern.pattern!r}")
    if problems:
        print("POTENTIAL LEAKS:")
        for line in problems:
            print("  " + line)
        raise SystemExit(1)
    print(f"leak scan: clean ({len(targets)} files)")


def make_bundle() -> Path:
    target = COLLAB / "bundle.zip"
    if target.exists():
        target.unlink()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in (DIST, ASSETS):
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    zf.write(path, Path("collab") / path.relative_to(COLLAB))
        for folder in (COLLAB / "tutorial", COLLAB / "team"):
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                if path.suffix not in {".py", ".md", ".json"}:
                    continue
                zf.write(path, Path("collab") / path.relative_to(COLLAB))
        zf.write(COLLAB / "README.md", "collab/README.md")
    print(f"bundle: {target} ({target.stat().st_size / 1024:.0f} KiB)")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", action="store_true", help="also write collab/bundle.zip")
    args = parser.parse_args()
    build_data()
    copy_assets()
    build_pages()
    build_extra_pages()
    check_leaks()
    if args.bundle:
        make_bundle()
    return 0


if __name__ == "__main__":
    sys.exit(main())
