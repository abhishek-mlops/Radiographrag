#!/usr/bin/env python3
"""Step 2: split a selected MultiCaRe subset into graph / dev / test by article.

    python3.10 scripts/02_split.py --domain pathology \
        --selection-dir data/interim/01_pathology \
        --image-scores data/interim/image_scores.parquet \
        --multicare-dir data/raw/multicare \
        --out-dir data/interim/02_split

    python3.10 scripts/02_split.py --domain radiology \
        --selection-dir data/interim/01_radiology \
        --multicare-dir data/raw/multicare \
        --test-from-year 2025 --out-dir data/interim/02_radiology_split

Articles that share a duplicate image (identical file, or a BiomedCLIP
near-duplicate confirmed by a pixel hash) or an identical case text are grouped
first, and each group goes to exactly one split. Test holds the most recent
articles (about 10%), dev a random 10% of the rest, graph everything else.

The split is meant to be frozen: the script refuses to overwrite an existing
split unless --force is given.
"""
import argparse
import base64
import html
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.split import (  # noqa: E402
    SPLITS, assign_splits, build_groups, find_duplicates, manifest, share_table, split_summary, write_json,
    year_table,
)


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |")
    return "\n".join(out) + "\n"


def img_tag(path: Path) -> str:
    if path.exists():
        return f'<img src="data:image/webp;base64,{base64.b64encode(path.read_bytes()).decode()}" alt="">'
    return '<div class="missing">missing</div>'


def write_dup_sheet(pairs: pd.DataFrame, root: Path, path: Path, n_confirmed: int = 60, n_similar: int = 40):
    conf = pairs[pairs["evidence"].isin(["identical_file", "near_duplicate"])].sort_values("cosine", ascending=False)
    sim = pairs[pairs["evidence"] == "similar_not_confirmed"].sort_values("cosine", ascending=False)
    pick = pd.concat([conf.head(n_confirmed), sim.head(n_similar)])
    cards = []
    for r in pick.itertuples():
        cards.append(f"""<figure><div class="pair">{img_tag(root / r.relpath_a)}{img_tag(root / r.relpath_b)}</div>
<figcaption><b>{html.escape(r.evidence)}</b> · cosine {r.cosine} · pixel-hash distance {r.hamming}<br>
{html.escape(r.pmcid_a)} ↔ {html.escape(r.pmcid_b)}</figcaption></figure>""")
    path.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>Duplicate check</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
body{{font:14px/1.4 system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:14px}}
figure{{margin:0;background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:6px}}
img{{width:100%;height:190px;object-fit:contain;background:#eee;border-radius:4px}}
.missing{{height:190px;display:grid;place-items:center;background:#eee}}
@media (prefers-color-scheme:dark){{body{{background:#161616;color:#ddd}}figure{{background:#222;border-color:#333}}img,.missing{{background:#2a2a2a}}}}
</style></head><body><h1>Cross-article duplicate check</h1>
<p>Confirmed pairs (identical file, or near-duplicate) put both articles in the same split. "similar_not_confirmed"
pairs look alike to BiomedCLIP but fail the pixel-hash check, so they are left alone. If confirmed pairs are not the
same picture, or similar pairs clearly are, tell me and the thresholds can change before the split is frozen.</p>
<main>{''.join(cards)}</main></body></html>""", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=["pathology", "radiology"], default="pathology")
    p.add_argument("--selection-dir", required=True, type=Path)
    p.add_argument("--multicare-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--image-scores", type=Path, default=None,
                   help="image_scores.parquet; its _embeddings.npy is used to find near-duplicate images")
    p.add_argument("--test-from-year", default="auto",
                   help="'auto' (most recent ~--test-frac of articles) or a year: all articles from that year on")
    p.add_argument("--test-frac", type=float, default=0.10)
    p.add_argument("--dev-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--dup-threshold", type=float, default=0.97, help="BiomedCLIP cosine for a near-duplicate candidate")
    p.add_argument("--max-hamming", type=int, default=10, help="Pixel-hash distance (of 64 bits) to confirm it")
    p.add_argument("--force", action="store_true", help="Overwrite an existing split")
    args = p.parse_args()

    out = args.out_dir
    if (out / "article_split.parquet").exists() and not args.force:
        sys.exit(f"{out} already holds a split. It should stay frozen once used; pass --force to overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sel = args.selection_dir
    if args.domain == "radiology":
        image_name, case_name, article_name = "case_images.parquet", "radiology_cases.parquet", \
            "radiology_articles.parquet"
    else:
        image_name, case_name, article_name = "pathology_images.parquet", "pathology_cases.parquet", \
            "pathology_articles.parquet"
    images = pd.read_parquet(sel / image_name)
    cases = pd.read_parquet(sel / case_name)
    arts = pd.read_parquet(sel / article_name)
    if args.domain == "radiology" and "image_kind" not in images:
        images["image_kind"] = images["resolved_image_type"].fillna("unknown")
    sel_stats = json.loads((sel / "stats.json").read_text())
    if sel_stats.get("pilot"):
        print("WARNING: the selection is a pilot sample; split the full selection for real use.")

    emb = None
    if args.image_scores:
        scores = pd.read_parquet(args.image_scores)
        all_emb = np.load(args.image_scores.with_name(args.image_scores.stem + "_embeddings.npy"))
        row = pd.Series(np.arange(len(scores)), index=scores["file"].to_numpy())
        idx = images["file"].map(row)
        emb = np.zeros((len(images), all_emb.shape[1]), dtype=np.float32)   # zero rows never match
        have = idx.notna().to_numpy()
        emb[have] = all_emb[idx[have].astype(int).to_numpy()].astype(np.float32)
        print(f"Embeddings for {int(have.sum()):,} of {len(images):,} images")
    else:
        print("No --image-scores: only identical files and identical case texts are checked.")

    image_files_available = int(sum((args.multicare_dir / rel).is_file() for rel in images["relpath"]))
    dup = find_duplicates(images, cases, args.multicare_dir, emb, args.dup_threshold, args.max_hamming)
    pairs = dup["pairs"]
    print(f"Duplicate evidence: {pairs['evidence'].value_counts().to_dict() if len(pairs) else {}}; "
          f"identical case texts: {sum(1 for l in dup['links'] if l[2] == 'identical_case_text')}")

    a = arts[["pmcid", "year"]].copy()
    a["n_cases"] = a["pmcid"].map(cases.groupby("pmcid").size()).fillna(0).astype(int)
    a["n_images"] = a["pmcid"].map(images.groupby("pmcid").size()).fillna(0).astype(int)
    a = build_groups(a, dup["links"])
    test_year = args.test_from_year if args.test_from_year == "auto" else int(args.test_from_year)
    res = assign_splits(a, test_year, args.test_frac, args.dev_frac, args.seed)

    split_of = res.articles.set_index("pmcid")["split"]
    images["split"] = images["pmcid"].map(split_of)
    cases["split"] = cases["pmcid"].map(split_of)
    arts = arts.merge(res.articles[["pmcid", "group_id", "split"]], on="pmcid", how="left")

    # leakage check: no confirmed duplicate may cross splits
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
    older = 0
    if res.stats["test_from_year"] is not None:
        older = int(((arts["split"] == "test") & (arts["year"] < res.stats["test_from_year"])).sum())

    # ---- outputs
    res.articles[["pmcid", "year", "group_id", "split", "n_cases", "n_images"]].to_parquet(
        out / "article_split.parquet", index=False)
    cases[["case_id", "pmcid", "split"]].to_parquet(out / "case_split.parquet", index=False)
    images[["file", "case_id", "pmcid", "split"]].to_parquet(out / "image_split.parquet", index=False)
    res.groups.to_parquet(out / "groups.parquet", index=False)
    pairs.drop(columns=["i", "j"], errors="ignore").to_csv(out / "duplicate_pairs.csv", index=False)
    if len(pairs):
        write_dup_sheet(pairs, args.multicare_dir, out / "duplicates_review.html")

    summary = split_summary(images, cases, arts)
    yt = year_table(arts)
    stats = {
        **res.stats,
        "test_articles_older_than_boundary_via_duplicate_groups": older,
        "near_duplicate_check_run": args.image_scores is not None,
        "image_files_available_for_duplicate_check": image_files_available,
        "images_in_duplicate_check": int(len(images)),
        "summary": summary.to_dict("records"),
        "duplicates": {
            "pairs_by_evidence": pairs["evidence"].value_counts().to_dict() if len(pairs) else {},
            "identical_case_text_links": sum(1 for l in dup["links"] if l[2] == "identical_case_text"),
            "similarity": dup["similarity"],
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

    shares = summary.set_index("split")["articles"] / summary["articles"].sum()
    sim = dup["similarity"] or {}
    q = sim.get("best_cross_article_cosine_quantiles") or {}
    if args.domain == "radiology":
        summary = summary.drop(columns=["micrographs", "gross"], errors="ignore")
    report = [
        f"# Step 2 data card: {args.domain} graph / dev / test split", "",
        f"Unit of split: groups of articles (an article plus any article sharing a duplicate image or an identical "
        f"case text). Seed {args.seed}.", "",
        "## Sizes", "", md_table(summary),
        f"Article shares: graph {100 * shares.get('graph', 0):.1f}%, dev {100 * shares.get('dev', 0):.1f}%, "
        f"test {100 * shares.get('test', 0):.1f}%.", "",
        f"**Test rule:** {res.stats['test_rule']}. Test articles older than that, pulled in through a duplicate "
        f"group: {older}.", "",
        "## Articles per year (choose the test year against your LLM's training cutoff)", "",
        md_table(yt.tail(15).assign(share_this_year_or_later=lambda d: (100 * d["share_this_year_or_later"]).round(1))
                 .rename(columns={"share_this_year_or_later": "% published this year or later"})),
        "## Duplicates across articles", "",
        f"- Image files present and checked for exact duplicates: {image_files_available:,} / {len(images):,}",
        f"- Identical image files: {plural(stats['duplicates']['pairs_by_evidence'].get('identical_file', 0), 'pair')}",
        f"- Identical case texts: {plural(stats['duplicates']['identical_case_text_links'], 'article link')}",
        f"- Article groups with more than one article: {res.stats['multi_article_groups']:,} "
        f"({res.stats['articles_in_multi_article_groups']:,} articles)",
        f"- Confirmed duplicates crossing splits: {confirmed_cross} (must be 0)",
    ]
    if args.image_scores:
        report += [
            f"- Near-duplicate images (cosine ≥ {args.dup_threshold}, pixel-hash distance ≤ {args.max_hamming}): "
            f"{plural(stats['duplicates']['pairs_by_evidence'].get('near_duplicate', 0), 'pair')}",
            f"- Similar but not confirmed (left in place): "
            f"{plural(stats['duplicates']['pairs_by_evidence'].get('similar_not_confirmed', 0), 'pair')}, "
            f"{similar_cross:,} of them across splits",
        ]
    else:
        report.append("- Near-duplicate image check: not run (no --image-scores supplied).")
    if q:
        report.append(f"- Best cross-article cosine per image: median {q['50%']:.3f}, 90% {q['90%']:.3f}, "
                      f"99% {q['99%']:.3f}, 99.9% {q['99.9%']:.3f}")
    if len(pairs):
        report += ["", "Pairs to eyeball: duplicates_review.html."]
    report += ["", "## Balance across splits (% of images in each split)", ""]
    balance_fields = [("image_kind", "Image modality")]
    if args.domain == "pathology":
        balance_fields = [("stain_primary", "Primary stain"), ("image_kind", "Image kind"),
                          ("tier", "Selection tier")]
    for col, title in balance_fields:
        if col in images:
            report += [f"### {title}", "", md_table(share_table(images, col).reset_index().rename(columns={col: title}))]
    report += ["## Files", "",
               "- `article_split.parquet`, `case_split.parquet`, `image_split.parquet`: the split, joinable on "
               "pmcid, case_id and file",
               "- `groups.parquet`: article groups; `duplicate_pairs.csv`: every pair considered",
               "- `split_manifest.json`: parameters and md5 of the inputs, to show the split was not changed later", ""]
    (out / "split_report.md").write_text("\n".join(report), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"Test rule: {res.stats['test_rule']}")
    print(f"Groups with >1 article: {res.stats['multi_article_groups']:,}; confirmed duplicates crossing splits: "
          f"{confirmed_cross}. Done in {time.time() - t0:.0f}s.")
    print("Data card:", out / "split_report.md")


if __name__ == "__main__":
    main()
