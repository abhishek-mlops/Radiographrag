#!/usr/bin/env python3
"""Step 1: ingest MultiCaRe and select the pathology subset.

Example:
    python scripts/01_select_pathology.py \
        --multicare-dir data/raw/multicare \
        --out-dir data/interim/01_pathology

Pilot on ~1,000 articles first:
    python scripts/01_select_pathology.py --multicare-dir data/raw/multicare \
        --out-dir data/interim/01_pathology_pilot --pilot-articles 1000
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag import multicare_schema as S  # noqa: E402
from pathographrag.image_check import load_scores  # noqa: E402
from pathographrag.ingest import select_pathology, write_outputs  # noqa: E402

TIER_ALIASES = {
    "A": S.TIER_AGREE,
    "B": S.TIER_GT_ONLY,
    "C": S.TIER_ML_UNLABELLED,
    "D": S.TIER_ML_CONFLICT,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--multicare-dir", required=True, type=Path,
                   help="Folder with metadata.parquet, cases.parquet, captions_and_labels.csv and PMC1..PMC9")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--keep-tiers", default="A,C",
                   help="Without --image-scores: comma-separated tiers to keep: A agree, B caption only, "
                        "C ML only (no caption type), D ML only (caption names another type). Default A,C")
    p.add_argument("--image-scores", type=Path, default=None,
                   help="image_scores.parquet from scripts/01a_score_images.py; switches to the image-check rules")
    p.add_argument("--drop-gross", action="store_true", help="With --image-scores: exclude gross specimen photos")
    p.add_argument("--rescue-b", action="store_true",
                   help="With --image-scores: keep tier-B images that the image check calls micrographs")
    p.add_argument("--pilot-articles", type=int, default=None,
                   help="Keep a random sample of this many articles (all their cases and images)")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--no-check-files", action="store_true",
                   help="Skip checking that image files exist (use when images are not downloaded yet)")
    p.add_argument("--require-image-files", action="store_true",
                   help="Exclude images whose file is missing on disk")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Processes for caption relabelling (about 20 s for 140K captions on one process)")
    p.add_argument("--no-caption-recovery", action="store_true",
                   help="Use only the released caption labels (conflicting images then all fall into tier C)")
    p.add_argument("--copy-images", action="store_true",
                   help="Copy kept images into <out-dir>/images, mirroring PMC1/PMC10/...")
    args = p.parse_args()

    tiers = [TIER_ALIASES.get(t.strip().upper(), t.strip()) for t in args.keep_tiers.split(",") if t.strip()]

    t0 = time.time()
    result = select_pathology(
        root=args.multicare_dir,
        keep_tiers=tiers,
        pilot_articles=args.pilot_articles,
        seed=args.seed,
        check_files=not args.no_check_files,
        require_image_files=args.require_image_files,
        recover_captions=not args.no_caption_recovery,
        n_jobs=args.n_jobs,
        image_scores=load_scores(args.image_scores) if args.image_scores else None,
        keep_gross=not args.drop_gross,
        rescue_b=args.rescue_b,
    )
    paths = write_outputs(result, args.out_dir, root=args.multicare_dir, copy_images=args.copy_images)

    k = result.stats["kept"]
    print(f"Kept {k['images']:,} pathology images from {k['cases']:,} cases in {k['articles']:,} articles "
          f"({time.time() - t0:.0f}s).")
    print("Candidates by tier:", result.stats["candidates_by_tier"])
    rec = result.stats["caption_recovery"]
    if rec["enabled"]:
        chk = rec["check_against_released_labels"]
        print(f"Recovered emptied caption labels for {rec['images_with_emptied_caption_labels_recovered']:,} images; "
              f"fidelity check: {100 * chk.get('image_type_match_share', 0):.1f}% of "
              f"{chk.get('images_compared', 0):,} released image types reproduced.")
    if result.stats["image_check"]["enabled"]:
        print("Kept by image kind:", k["image_kind"])
    print("Excluded:", result.stats["excluded_by_reason"])
    print("Data card:", paths["report"])


if __name__ == "__main__":
    main()
