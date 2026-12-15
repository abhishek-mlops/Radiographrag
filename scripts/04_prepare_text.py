#!/usr/bin/env python3
"""Step 4: number case sentences and figure captions, then build retrieval chunks.

    python3.10 scripts/04_prepare_text.py --domain pathology --selection-dir data/interim/01_pathology \
        --split-dir data/interim/02_split --out-dir data/interim/04_text

For radiology, set --domain radiology and point at its selection and split directories.
Writes sentences.parquet (case_id, sent_id, start, end, text, split),
captions.parquet (case_id, caption_id, file, text, split),
chunks.parquet (chunk_id, case_id, first_sent, last_sent, text, split),
image_refs.parquet (file, case_id, mention, sent_id, resolved, split) and text_report.md.
Sentence and caption numbers are 1-based and are what step 5 cites.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.text_prep import prepare_cases  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=["pathology", "radiology"], default="pathology")
    p.add_argument("--selection-dir", required=True, type=Path)
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args()
    t0 = time.time()

    if args.domain == "radiology":
        cases_name, images_name = "radiology_cases.parquet", "case_images.parquet"
    else:
        cases_name, images_name = "pathology_cases.parquet", "pathology_images.parquet"
    cases = pd.read_parquet(args.selection_dir / cases_name)
    images = pd.read_parquet(args.selection_dir / images_name)
    split = pd.read_parquet(args.split_dir / "case_split.parquet")[["case_id", "split"]]
    cases = cases.merge(split, on="case_id", how="left")
    if cases["split"].isna().any():
        print(f"WARNING: {int(cases['split'].isna().sum())} cases have no split")
    out = prepare_cases(
        cases[["case_id", "case_text", "split"]],
        images[["file", "case_id", "case_substring", "caption"]],
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_parquet(args.out_dir / f"{name}.parquet", index=False)

    s, c, r, caps = out["sentences"], out["chunks"], out["image_refs"], out["captions"]
    per_case = s.groupby("case_id").size()
    imgs_with_mention = r[r["mention"].notna()]["file"].nunique()
    imgs_resolved = r[r["resolved"]]["file"].nunique()
    n_img = images["file"].nunique()
    long_cases = int((cases["case_text"].fillna("").str.len() > 45000).sum())
    lines = [
        f"# Step 4 data card: {args.domain} text preparation", "",
        "| Item | Count |", "| --- | ---: |",
        f"| Cases | {len(cases):,} |",
        f"| Sentences | {len(s):,} (median {per_case.median():.0f} per case, max {per_case.max():,}) |",
        f"| Numbered image captions | {len(caps):,} |",
        f"| Retrieval chunks | {len(c):,} |",
        f"| Images with a figure mention in the release | {imgs_with_mention:,} of {n_img:,} |",
        f"| Images linked to at least one sentence | {imgs_resolved:,} |",
        f"| Cases longer than 45,000 characters (truncated in step 5) | {long_cases:,} |",
        "", "Sentences by split:", "",
        "| Split | Cases | Sentences | Chunks |", "| --- | ---: | ---: | ---: |",
    ]
    for sp in ("graph", "dev", "test"):
        lines.append(f"| {sp} | {int((cases['split'] == sp).sum()):,} | {int((s['split'] == sp).sum()):,} | "
                     f"{int((c['split'] == sp).sum()):,} |")
    (args.out_dir / "text_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Done in {time.time() - t0:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
