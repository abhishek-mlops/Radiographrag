#!/usr/bin/env python3
"""Step 1a (GPU): tag every pathology-candidate image with its image kind.

    python3.10 scripts/01a_score_images.py --multicare-dir data/raw/multicare \
        --out data/interim/image_scores.parquet --device cuda:0 --n-jobs 8

Writes image_scores.parquet (one row per candidate image: kind probabilities and
the chosen kind), image_scores_embeddings.npy (BiomedCLIP image embeddings, same
row order) and image_scores_meta.json (model and prompts). Then run step 1 with
--image-scores to use it. Needs: open_clip_torch, transformers, timm, torch, Pillow.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.image_check import BIOMEDCLIP, ImageScorer, save_scores  # noqa: E402
from pathographrag.ingest import classify_images, load_images  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--multicare-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda", help="cuda, cuda:0, cuda:1 or cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-jobs", type=int, default=8, help="Image-loading workers and caption-relabelling processes")
    p.add_argument("--model", default=BIOMEDCLIP, help=argparse.SUPPRESS)
    p.add_argument("--limit", type=int, default=None, help="Score only the first N candidates (smoke test)")
    args = p.parse_args()

    t0 = time.time()
    imgs = classify_images(load_images(args.multicare_dir), n_jobs=args.n_jobs)
    cand = imgs[imgs["tier"].notna()][["file", "relpath", "tier"]].reset_index(drop=True)
    if args.limit:
        cand = cand.head(args.limit)
    paths = [str(args.multicare_dir / r) for r in cand["relpath"]]
    print(f"{len(cand):,} pathology-candidate images to score ({time.time() - t0:.0f}s to list them)")

    scorer = ImageScorer(args.model, device=args.device)
    scores, embs = scorer.score(paths, batch_size=args.batch_size, num_workers=args.n_jobs)
    out = scores.copy()
    out.insert(0, "file", cand["file"].values)
    out.insert(1, "relpath", cand["relpath"].values)
    out.insert(2, "tier", cand["tier"].values)
    written = save_scores(out, embs, scorer.metadata(), args.out)

    print(f"Done in {time.time() - t0:.0f}s. Unreadable images: {int((~out['readable']).sum()):,}")
    table = out.groupby(["tier", "image_kind"]).size().unstack(fill_value=0)
    print("Image kind by tier:")
    print(table.to_string())
    print("Wrote:", ", ".join(written.values()))


if __name__ == "__main__":
    main()
