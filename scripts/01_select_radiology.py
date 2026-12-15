#!/usr/bin/env python3
"""Select MultiCaRe cases with radiology images and retain their related evidence.

Example:
    python scripts/01_select_radiology.py --multicare-dir data/raw/multicare \
        --out-dir data/interim/01_radiology

Pilot:
    python scripts/01_select_radiology.py --multicare-dir data/raw/multicare \
        --out-dir data/interim/01_radiology_pilot --pilot-articles 100
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.radiology import select_radiology, write_radiology_outputs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--multicare-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--pilot-articles", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-caption-recovery", action="store_true")
    parser.add_argument("--no-check-files", action="store_true")
    args = parser.parse_args()

    started = time.time()
    result = select_radiology(
        root=args.multicare_dir,
        pilot_articles=args.pilot_articles,
        seed=args.seed,
        check_files=not args.no_check_files,
        recover_captions=not args.no_caption_recovery,
        n_jobs=args.n_jobs,
    )
    paths = write_radiology_outputs(result, args.out_dir)
    print(f"Selected {result.stats['cases']:,} cases, {result.stats['radiology_images']:,} radiology images, "
          f"and {result.stats['ancillary_images']:,} ancillary images.")
    print(f"Report: {paths['report']}")
    print(f"Done in {time.time() - started:.0f}s.")


if __name__ == "__main__":
    main()
