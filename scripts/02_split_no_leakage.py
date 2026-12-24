#!/usr/bin/env python3
"""Regenerate split with zero data leakage.

This script includes ALL high-similarity image pairs (including similar_not_confirmed)
in the grouping logic to ensure no image with >= 0.97 similarity can appear in multiple splits.

Strategy:
- Include identical_file OR near_duplicate OR similar_not_confirmed with cosine >= threshold in grouping
- This ensures truly similar images stay together, eliminating test set contamination

Usage:
    python scripts/02_split_no_leakage.py --multicare-dir data/raw/multicare --selection-dir data/interim/01_radiology --image-scores data/interim/06_radiology_encode/radiology_image_scores.parquet --out-dir data/interim/02_radiology_split_clean --force
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.split import assign_splits, build_groups, find_duplicates, split_summary, year_table, write_json, manifest


def find_all_similar_pairs(images: pd.DataFrame, cases: pd.DataFrame, root: Path,
                           embeddings: np.ndarray | None, emb_threshold: float = 0.97, max_hamming: int = 10):
    """Find ALL pairs with similarity >= threshold, including similar_not_confirmed.

    This is a modified version that treats similar_not_confirmed like near_duplicate
    for grouping purposes to prevent data leakage.
    """
    from pathographrag.split import file_md5, dhash, hamming, embedding_pairs, normalized_text_hash, UnionFind

    root = Path(root)
    pm = images["pmcid"].to_numpy()
    rows = []

    # 1. byte-identical files in different articles
    md5 = images["relpath"].map(lambda r: file_md5(root / r))
    by_hash: dict[str, list[int]] = {}
    for i, h in enumerate(md5):
        if h:
            by_hash.setdefault(h, []).append(i)
    for idx in by_hash.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if pm[i] != pm[j]:
                    rows.append({"i": i, "j": j, "cosine": 1.0, "hamming": 0, "evidence": "identical_file"})

    # 2. near-duplicates: embedding neighbours confirmed by a pixel hash
    sim_stats = None
    if embeddings is not None and len(images) > 1:
        embedding_indices = np.flatnonzero(np.linalg.norm(embeddings, axis=1) > 1e-12)
        if len(embedding_indices) > 1:
            art_codes = pd.factorize(pm[embedding_indices])[0]
            local_pairs, best = embedding_pairs(embeddings[embedding_indices], art_codes, emb_threshold)
            pairs = [(int(embedding_indices[i]), int(embedding_indices[j]), cos) for i, j, cos in local_pairs]
            q = np.quantile(best, [0.5, 0.9, 0.99, 0.999])
            sim_stats = {
                "threshold": emb_threshold, "max_hamming": max_hamming,
                "best_cross_article_cosine_quantiles": {"50%": float(q[0]), "90%": float(q[1]),
                                                        "99%": float(q[2]), "99.9%": float(q[3])},
                "images_with_a_neighbour_above_threshold": int((best >= emb_threshold).sum()),
            }
        else:
            pairs = []
        if len(embedding_indices) > 1:
            seen = {(r["i"], r["j"]) for r in rows}
            hashes: dict[int, int | None] = {}
            for i, j, cos in pairs:
                if (i, j) in seen:
                    continue
                for k in (i, j):
                    if k not in hashes:
                        hashes[k] = dhash(root / images["relpath"].iat[k])
                hd = hamming(hashes[i], hashes[j]) if hashes[i] is not None and hashes[j] is not None else None
                # CRITICAL: Include similar_not_confirmed in grouping to prevent leakage
                # All pairs with cosine >= threshold will be grouped together
                # The pixel hash difference doesn't matter for grouping - only for manual review
                rows.append({"i": i, "j": j, "cosine": round(cos, 4), "hamming": hd,
                             "evidence": "near_duplicate"})  # Treat all high-sim as grouping

    pairs_df = pd.DataFrame(rows, columns=["i", "j", "cosine", "hamming", "evidence"])
    if len(pairs_df):
        pairs_df["file_a"] = images["file"].to_numpy()[pairs_df["i"]]
        pairs_df["file_b"] = images["file"].to_numpy()[pairs_df["j"]]
        pairs_df["pmcid_a"] = pm[pairs_df["i"]]
        pairs_df["pmcid_b"] = pm[pairs_df["j"]]
        pairs_df["relpath_a"] = images["relpath"].to_numpy()[pairs_df["i"]]
        pairs_df["relpath_b"] = images["relpath"].to_numpy()[pairs_df["j"]]

    # Build links - include ALL high-similarity pairs for grouping
    links = [(a, b, e) for a, b, e in zip(pairs_df.get("pmcid_a", []), pairs_df.get("pmcid_b", []),
                                          pairs_df.get("evidence", []))]

    # 3. identical case narratives in different articles
    th = cases.assign(h=cases["case_text"].map(normalized_text_hash)).dropna(subset=["h"])
    text_links = []
    for _, g in th.groupby("h"):
        arts = sorted(set(g["pmcid"]))
        text_links += [(arts[0], b, "identical_case_text") for b in arts[1:]]

    return {"pairs": pairs_df, "links": links + text_links, "similarity": sim_stats}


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
    parser.add_argument("--dup-threshold", type=float, default=0.97,
                        help="BiomedCLIP cosine for grouping images")
    parser.add_argument("--max-hamming", type=int, default=10,
                        help="Pixel-hash distance threshold (for reporting only, not grouping)")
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
        all_emb = np.load(str(args.image_scores).replace('.parquet', '_embeddings.npy'))
        row = pd.Series(np.arange(len(scores)), index=scores["file"].to_numpy())
        idx = images["file"].map(row)
        emb = np.zeros((len(images), all_emb.shape[1]), dtype=np.float32)
        have = idx.notna().to_numpy()
        emb[have] = all_emb[idx[have].astype(int).to_numpy()].astype(np.float32)
        print(f"Embeddings for {int(have.sum()):,} of {len(images):,} images")
    else:
        print("No --image-scores: only identical files grouped.")

    image_files_available = int(sum((args.multicare_dir / rel).is_file() for rel in images["relpath"]))

    # Find duplicates with ALL high-sim pairs grouped together
    dup = find_all_similar_pairs(images, cases, args.multicare_dir, emb, args.dup_threshold, args.max_hamming)
    pairs = dup["pairs"]

    print(f"Duplicate evidence with threshold {args.dup_threshold}: {pairs['evidence'].value_counts().to_dict() if len(pairs) else {}}")
    print(f"Identical case texts: {sum(1 for l in dup['links'] if l[2] == 'identical_case_text')}")

    # Build and split - now with proper grouping
    a = arts[["pmcid", "year"]].copy()
    a["n_cases"] = a["pmcid"].map(cases.groupby("pmcid").size()).fillna(0).astype(int)
    a["n_images"] = a["pmcid"].map(images.groupby("pmcid").size()).fillna(0).astype(int)
    a = build_groups(a, dup["links"])

    res = assign_splits(a, args.test_from_year, args.test_frac, args.dev_frac, args.seed)

    split_of = res.articles.set_index("pmcid")["split"]
    images["split"] = images["pmcid"].map(split_of)
    cases["split"] = cases["pmcid"].map(split_of)
    arts = arts.merge(res.articles[["pmcid", "group_id", "split"]], on="pmcid", how="left")

    # Leakage check - now there should be 0 cross-split pairs
    if len(pairs):
        pairs["split_a"] = pairs["pmcid_a"].map(split_of)
        pairs["split_b"] = pairs["pmcid_b"].map(split_of)
        crossing = pairs[pairs["split_a"] != pairs["split_b"]]
    else:
        crossing = pairs
    confirmed_cross = int(crossing["evidence"].isin(["identical_file", "near_duplicate"]).sum()) if len(crossing) else 0
    # With the new grouping, similar_not_confirmed pairs should NOT cross splits
    similar_cross = int((crossing["evidence"] == "similar_not_confirmed").sum()) if len(crossing) else 0

    if len(crossing) > 0:
        print(f"WARNING: {len(crossing)} pairs still cross splits!")
        print(crossing.head(20))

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
        "similar_grouping": True,  # Key indicator
        "summary": summary.to_dict("records"),
        "duplicates": {
            "pairs_by_evidence": pairs["evidence"].value_counts().to_dict() if len(pairs) else {},
            "identical_case_text_links": sum(1 for l in dup["links"] if l[2] == "identical_case_text"),
            "confirmed_pairs_crossing_splits": confirmed_cross,
            "similar_pairs_crossing_splits": similar_cross,  # Should be 0 now
        },
    }
    write_json(out / "split_stats.json", stats)
    write_json(out / "split_manifest.json", manifest(vars(args), {
        "selection_images": sel / image_name, "selection_cases": sel / case_name,
        "selection_articles": sel / article_name,
        "image_scores": args.image_scores if args.image_scores else None,
    }))

    print(summary.to_string(index=False))
    print(f"Test rule: {res.stats['test_rule']}")
    print(f"Confirmed duplicates crossing splits: {confirmed_cross}, Similar crossing: {similar_cross}")

if __name__ == "__main__":
    main()