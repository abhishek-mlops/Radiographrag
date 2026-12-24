#!/usr/bin/env python3
"""Regenerate split with stricter duplicate detection to prevent data leakage.

This script reruns the split with:
1. Lower cosine threshold (0.96 instead of 0.97) to catch more near-duplicates
2. Or lower hamming threshold to include more pixel-confirmed pairs

Usage:
    python scripts/02_split_stricter.py --multicare-dir data/raw/multicare --selection-dir data/interim/01_radiology --image-scores data/interim/06_encode --out-dir data/interim/02_radiology_split_stricter
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.split import assign_splits, build_groups, find_duplicates, split_summary, year_table, write_json, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", choices=["radiology"], default="radiology")
    parser.add_argument("--selection-dir", required=True, type=Path)
    parser.add_argument("--multicare-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--image-scores", type=Path, default=None,
                        help="image_scores.parquet; its _embeddings.npy is used to find near-duplicate images")
    parser.add_argument("--test-from-year", type=int, default=2025)
    parser.add_argument("--test-frac", type=float, default=0.10)
    parser.add_argument("--dev-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--dup-threshold", type=float, default=0.95,  # VERY STRICTER
                        help="BiomedCLIP cosine for a near-duplicate candidate")
    parser.add_argument("--max-hamming", type=int, default=10,
                        help="Pixel-hash distance (of 64 bits) to confirm it")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output")
    args = parser.parse_args()

    out = args.out_dir
    if (out / "article_split.parquet").exists() and not args.force:
        sys.exit(f"{out} already has a split. Use --force to overwrite.")
    out.mkdir(parents=True, exist_ok=True)

    sel = args.selection_dir
    image_name, case_name, article_name = "case_images.parquet", "radiology_cases.parquet", "radiology_articles.parquet"
    images = pd.read_parquet(sel / image_name)
    cases = pd.read_parquet(sel / case_name)
    arts = pd.read_parquet(sel / article_name)

    if "image_kind" not in images:
        images["image_kind"] = images["resolved_image_type"].fillna("unknown")

    # Load embeddings
    emb = None
    if args.image_scores:
        scores = pd.read_parquet(args.image_scores)
        all_emb = np.load(args.image_scores.with_name(args.image_scores.stem + "_embeddings.npy"))
        row = pd.Series(np.arange(len(scores)), index=scores["file"].to_numpy())
        idx = images["file"].map(row)
        emb = np.zeros((len(images), all_emb.shape[1]), dtype=np.float32)
        have = idx.notna().to_numpy()
        emb[have] = all_emb[idx[have].astype(int).to_numpy()].astype(np.float32)
        print(f"Embeddings for {int(have.sum()):,} of {len(images):,} images")
    else:
        print("No --image-scores: only identical files and identical case texts are checked.")

    image_files_available = int(sum((args.multicare_dir / rel).is_file() for rel in images["relpath"]))

    # Find duplicates with stricter threshold
    dup = find_duplicates(images, cases, args.multicare_dir, emb, args.dup_threshold, args.max_hamming)
    pairs = dup["pairs"]

    print(f"Duplicate evidence with threshold {args.dup_threshold}: {pairs['evidence'].value_counts().to_dict() if len(pairs) else {}}")
    print(f"Identical case texts: {sum(1 for l in dup['links'] if l[2] == 'identical_case_text')}")

    # Build and split
    a = arts[["pmcid", "year"]].copy()
    a["n_cases"] = a["pmcid"].map(cases.groupby("pmcid").size()).fillna(0).astype(int)
    a["n_images"] = a["pmcid"].map(images.groupby("pmcid").size()).fillna(0).astype(int)
    a = build_groups(a, dup["links"])

    res = assign_splits(a, args.test_from_year, args.test_frac, args.dev_frac, args.seed)

    split_of = res.articles.set_index("pmcid")["split"]
    images["split"] = images["pmcid"].map(split_of)
    cases["split"] = cases["pmcid"].map(split_of)
    arts = arts.merge(res.articles[["pmcid", "group_id", "split"]], on="pmcid", how="left")

    # Leakage check
    if len(pairs):
        pairs["split_a"] = pairs["pmcid_a"].map(split_of)
        pairs["split_b"] = pairs["pmcid_b"].map(split_of)
        crossing = pairs[pairs["split_a"] != pairs["split_b"]]
    else:
        crossing = pairs
    confirmed_cross = int(crossing["evidence"].isin(["identical_file", "near_duplicate"]).sum()) if len(crossing) else 0
    similar_cross = int((crossing["evidence"] == "similar_not_confirmed").sum()) if len(crossing) else 0

    if confirmed_cross:
        raise RuntimeError(f"{confirmed_cross} confirmed duplicate pairs cross splits; grouping failed")

    # Output
    res.articles[["pmcid", "year", "group_id", "split", "n_cases", "n_images"]].to_parquet(
        out / "article_split.parquet", index=False)
    cases[["case_id", "pmcid", "split"]].to_parquet(out / "case_split.parquet", index=False)
    images[["file", "case_id", "pmcid", "split"]].to_parquet(out / "image_split.parquet", index=False)
    res.groups.to_parquet(out / "groups.parquet", index=False)
    pairs.drop(columns=["i", "j"], errors="ignore").to_csv(out / "duplicate_pairs.csv", index=False)

    # Stats
    summary = split_summary(images, cases, arts)
    yt = year_table(arts)
    stats = {
        **res.stats,
        "test_from_year": args.test_from_year,
        "dup_threshold": args.dup_threshold,
        "max_hamming": args.max_hamming,
        "summary": summary.to_dict("records"),
        "duplicates": {
            "pairs_by_evidence": pairs["evidence"].value_counts().to_dict() if len(pairs) else {},
            "identical_case_text_links": sum(1 for l in dup["links"] if l[2] == "identical_case_text"),
            "confirmed_pairs_crossing_splits": confirmed_cross,
            "similar_unconfirmed_pairs_crossing_splits": similar_cross,
        },
    }
    write_json(out / "split_stats.json", stats)
    write_json(out / "split_manifest.json", manifest(vars(args), {
        "selection_images": sel / image_name, "selection_cases": sel / case_name,
        "selection_articles": sel / article_name,
        **({"image_scores": args.image_scores} if args.image_scores else {}),
    }))

    print(summary.to_string(index=False))
    print(f"Test rule: {res.stats['test_rule']}")
    print(f"Confirmed duplicates crossing splits: {confirmed_cross}, Similar unconfirmed: {similar_cross}")

if __name__ == "__main__":
    main()