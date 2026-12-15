#!/usr/bin/env python3
"""Download MultiCaRe from Zenodo (latest version by default).

Tables only (~350 MB):
    python scripts/00_download_multicare.py --dest data/raw/multicare --images none
Tables plus pathology images only (downloads each image zip, keeps only pathology):
    python scripts/00_download_multicare.py --dest data/raw/multicare --images pathology
Re-running in pathology mode only downloads zips that hold wanted images not yet on disk.

Everything (~3 GB on disk):
    python scripts/00_download_multicare.py --dest data/raw/multicare --images all

Already downloaded with multiversity's MedicalDatasetCreator? Skip this script and
point step 1 at <directory>/whole_multicare_dataset instead.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.zenodo import CONCEPT_RECORD_ID, ZENODO_API, fetch_multicare  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--images", choices=["none", "pathology", "all"], default="pathology")
    p.add_argument("--record-id", default=CONCEPT_RECORD_ID,
                   help="Zenodo record id. The default concept id resolves to the newest version; "
                        "pin a specific version id for reproducible runs.")
    p.add_argument("--keep-zips", action="store_true", help="Keep PMC*.zip after extraction")
    p.add_argument("--include-abstracts", action="store_true")
    p.add_argument("--n-jobs", type=int, default=1, help="Processes for caption relabelling")
    p.add_argument("--api-base", default=ZENODO_API, help=argparse.SUPPRESS)
    args = p.parse_args()

    summary = fetch_multicare(args.dest, images=args.images, record_id=args.record_id, api=args.api_base,
                              keep_zips=args.keep_zips, include_abstracts=args.include_abstracts,
                              n_jobs=args.n_jobs)
    print(json.dumps(summary, indent=2))
    print(f"Record details saved to {args.dest / '_zenodo_record.json'}; pin its record_id in your methods.")


if __name__ == "__main__":
    main()
