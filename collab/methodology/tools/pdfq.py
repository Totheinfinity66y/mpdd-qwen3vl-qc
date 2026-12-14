#!/usr/bin/env python3
"""Read a paper PDF and capture figures for the methodology notes.

Run with the ``sjtu`` interpreter from anywhere::

    python -I pdfq.py info <pdf>                     # first lines + page count
    python -I pdfq.py text <pdf> --page 4            # plain text of one page (1-based)
    python -I pdfq.py grep <pdf> "intrinsic rank"    # page numbers + context
    python -I pdfq.py page <pdf> --page 3 --out p3.png        # whole page PNG
    python -I pdfq.py crop <pdf> --page 3 --clip 50,120,560,420 --out fig.png
                                                     # clip = x0,y0,x1,y1 in PDF points

Crop coordinates are found by looking at the whole-page PNG first; one PDF point
is one pixel at 72 dpi, so multiply the pixel position by 72/dpi.
"""
from __future__ import annotations

import argparse
import sys

import pymupdf


def open_pdf(path: str) -> pymupdf.Document:
    return pymupdf.open(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info")
    p.add_argument("pdf")
    p = sub.add_parser("text")
    p.add_argument("pdf")
    p.add_argument("--page", type=int, required=True)
    p = sub.add_parser("grep")
    p.add_argument("pdf")
    p.add_argument("pattern")
    p.add_argument("--context", type=int, default=160)
    for name in ("page", "crop"):
        p = sub.add_parser(name)
        p.add_argument("pdf")
        p.add_argument("--page", type=int, required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--dpi", type=int, default=150)
        if name == "crop":
            p.add_argument("--clip", required=True)
    args = parser.parse_args()

    doc = open_pdf(args.pdf)
    if args.cmd == "info":
        print(f"pages: {doc.page_count}")
        print(doc[0].get_text()[:700])
        return 0
    if args.cmd == "text":
        print(doc[args.page - 1].get_text())
        return 0
    if args.cmd == "grep":
        import re

        rx = re.compile(args.pattern, re.I)
        for index, page in enumerate(doc):
            flat = " ".join(page.get_text().split())
            for match in rx.finditer(flat):
                lo, hi = max(0, match.start() - args.context), min(len(flat), match.end() + args.context)
                print(f"[page {index + 1}] ...{flat[lo:hi]}...")
        return 0
    page = doc[args.page - 1]
    if args.cmd == "page":
        page.get_pixmap(dpi=args.dpi).save(args.out)
    else:
        x0, y0, x1, y1 = (float(v) for v in args.clip.split(","))
        page.get_pixmap(dpi=args.dpi, clip=pymupdf.Rect(x0, y0, x1, y1)).save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
