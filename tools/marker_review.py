#!/usr/bin/env python3
"""Validate caption marker extraction against your corrections (objective O1: F1 >= 0.90).

1) Make the review sheet (200 distinct captions from graph and dev, never test):
    python3.10 tools/marker_review.py sample --extract-dir data/interim/05_extract \
        --selection-dir data/interim/01_pathology --out data/interim/05_review/marker_review.csv

2) Open the CSV. For each row read the caption, then edit the `corrected` column so it lists
   exactly the marker results the caption states, in the same format as `extracted`:
       CD34 +; S100 -; Ki-67 + 30%; EMA ?; CD99 .
   + positive, - negative, ? equivocal, . named without a result. Order and spelling of the
   marker names do not matter (CK7, CK-7 and cytokeratin 7 count as the same marker).
   Leave `corrected` empty when the caption states no marker. Use `notes` for anything odd.

3) Score it:
    python3.10 tools/marker_review.py score --review data/interim/05_review/marker_review.csv
"""
import argparse
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.markers import canonical_marker  # noqa: E402

SIGN = {"positive": "+", "negative": "-", "equivocal": "?", "not_stated": "."}
MARKERISH = re.compile(
    r"immuno|\bihc\b|positiv|negativ|\bcd\s?\d|\bck\s?\d|ki-?67|mib-?1|s-?100|ttf|desmin|actin|\bsox|gata|\bpax|"
    r"her-?2|p63|p40|p53|p16|\bish\b|\bfish\b|express|\+|reactiv", re.I)


def format_markers(rows: pd.DataFrame) -> str:
    parts = []
    for r in rows.itertuples():
        s = f"{r.marker} {SIGN.get(r.result, '.')}"
        if pd.notna(r.percent):
            s += f" {r.percent:g}%"
        parts.append(s)
    return "; ".join(parts)


def parse_markers(text) -> set[tuple[str, str]]:
    out = set()
    for part in str(text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(.*?)\s*([+\-?.])(\s.*)?$", part)
        name, sign = (m.group(1), m.group(2)) if m and m.group(1).strip() else (part, ".")
        name = canonical_marker(name)
        if name:
            out.add((name.lower(), sign))
    return out


def sample(args) -> None:
    meta = pd.read_parquet(args.extract_dir / "caption_extraction.parquet")
    markers = pd.read_parquet(args.extract_dir / "image_markers.parquet")
    caps = pd.read_parquet(args.selection_dir / "pathology_images.parquet")[["file", "caption"]]
    meta = meta.merge(caps, on="file", how="left")
    meta = meta[meta["split"].isin(["graph", "dev"]) & meta["error"].isna()]
    meta = meta.drop_duplicates("caption_key")
    rich = meta[meta["caption"].fillna("").str.contains(MARKERISH)]
    plain = meta.drop(rich.index)
    rng = random.Random(args.seed)
    pick = rich.loc[rng.sample(list(rich.index), min(args.n_marker, len(rich)))]
    pick = pd.concat([pick, plain.loc[rng.sample(list(plain.index), min(args.n_other, len(plain)))]])
    pick = pick.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    by_file = {f: g for f, g in markers.groupby("file")}
    pick["extracted"] = [format_markers(by_file[f]) if f in by_file else "" for f in pick["file"]]
    sheet = pd.DataFrame({
        "review_id": [f"M{i:03d}" for i in range(1, len(pick) + 1)],
        "caption": pick["caption"], "extracted": pick["extracted"], "corrected": pick["extracted"],
        "notes": "", "file": pick["file"], "caption_key": pick["caption_key"],
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(args.out, index=False)
    print(f"Wrote {len(sheet)} captions ({len(pick) - min(args.n_other, len(plain))} with marker-like wording) to {args.out}")
    print(__doc__.split("2)")[1].split("3)")[0].strip())


def bootstrap_f1(per_row, n=2000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        tp = fp = fn = 0
        for _ in range(len(per_row)):
            a, b, c = per_row[rng.randrange(len(per_row))]
            tp, fp, fn = tp + a, fp + b, fn + c
        vals.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def score(args) -> None:
    df = pd.read_csv(args.review, dtype=str, keep_default_na=False)
    per_row, name_tp, name_fp, name_fn, sign_ok, sign_n = [], 0, 0, 0, 0, 0
    fps, fns = [], []
    for r in df.itertuples():
        pred, gold = parse_markers(r.extracted), parse_markers(r.corrected)
        tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
        per_row.append((tp, fp, fn))
        pn, gn = {m for m, _ in pred}, {m for m, _ in gold}
        name_tp, name_fp, name_fn = name_tp + len(pn & gn), name_fp + len(pn - gn), name_fn + len(gn - pn)
        gsign = dict(gold)
        for m, s in pred:
            if m in gsign:
                sign_n += 1
                sign_ok += s == gsign[m]
        fps += [(r.review_id, m, s) for m, s in pred - gold]
        fns += [(r.review_id, m, s) for m, s in gold - pred]
    TP, FP, FN = (sum(x[i] for x in per_row) for i in range(3))
    prec = TP / (TP + FP) if TP + FP else float("nan")
    rec = TP / (TP + FN) if TP + FN else float("nan")
    f1 = 2 * TP / (2 * TP + FP + FN) if TP else 0.0
    lo, hi = bootstrap_f1(per_row)
    nf1 = 2 * name_tp / (2 * name_tp + name_fp + name_fn) if name_tp else 0.0
    print(f"Captions reviewed: {len(df)}; marker results in your corrections: {TP + FN}")
    print(f"Marker + polarity: precision {prec:.3f}, recall {rec:.3f}, F1 {f1:.3f} (95% CI {lo:.3f}-{hi:.3f})")
    print(f"Marker names only: F1 {nf1:.3f}; polarity correct when the marker matches: "
          f"{sign_ok}/{sign_n} = {sign_ok / sign_n:.3f}" if sign_n else "")
    print(f"Target F1 >= 0.90: {'MET' if f1 >= 0.90 else 'NOT MET'} (the sample is enriched for marker-bearing captions)")
    if fps:
        print("\nExtracted but not in your corrections (false positives):")
        for x in fps[:25]:
            print("  ", *x)
    if fns:
        print("\nIn your corrections but not extracted (misses or wrong polarity):")
        for x in fns[:25]:
            print("  ", *x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--extract-dir", required=True, type=Path)
    s.add_argument("--selection-dir", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--n-marker", type=int, default=150)
    s.add_argument("--n-other", type=int, default=50)
    s.add_argument("--seed", type=int, default=5)
    c = sub.add_parser("score")
    c.add_argument("--review", required=True, type=Path)
    args = ap.parse_args()
    sample(args) if args.cmd == "sample" else score(args)


if __name__ == "__main__":
    main()
