#!/usr/bin/env python3
"""Step 5: extract radiology findings and quoted evidence using a local vLLM endpoint.

Run a small graph-library pilot first:
    python scripts/05_extract_radiology.py --text-dir data/interim/04_radiology_text \
        --split-dir data/interim/02_radiology_split --out-dir data/interim/05_radiology_extract_pilot \
        --splits graph --limit 20
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.llm import LLMClient, prompt_version, run_batch  # noqa: E402
from pathographrag.radiology_extract import (  # noqa: E402
    RADIOLOGY_SCHEMA,
    RADIOLOGY_SYSTEM,
    build_case_items,
    source_map,
    validate_extraction,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text-dir", required=True, type=Path)
    parser.add_argument("--split-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="soketlabs/eka-1")
    parser.add_argument("--splits", default="graph", help="Comma-separated: graph,dev,test")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Deterministic pilot limit")
    parser.add_argument("--mode", default="plain",
                        choices=["response_format", "structured_outputs", "guided_json", "plain"])
    parser.add_argument("--exclude-ids", type=str, default=None,
                        help="Comma-separated list of case IDs to exclude from extraction")
    args = parser.parse_args()

    started = time.time()
    out = args.out_dir
    (out / "cache").mkdir(parents=True, exist_ok=True)
    cases = pd.read_parquet(args.split_dir / "case_split.parquet")
    selected_splits = {value.strip() for value in args.splits.split(",") if value.strip()}
    case_ids = sorted(cases.loc[cases["split"].isin(selected_splits), "case_id"])
    if args.exclude_ids:
        exclude_set = set(args.exclude_ids.split(","))
        case_ids = [cid for cid in case_ids if cid not in exclude_set]
    if args.limit:
        case_ids = sorted(
            case_ids, key=lambda case_id: hashlib.md5(f"radiology-pilot-{case_id}".encode()).hexdigest()
        )[:args.limit]
    sentences = pd.read_parquet(args.text_dir / "sentences.parquet")
    captions = pd.read_parquet(args.text_dir / "captions.parquet")
    sentences = sentences[sentences["case_id"].isin(case_ids)]
    captions = captions[captions["case_id"].isin(case_ids)]
    items, truncated = build_case_items(sentences, captions, case_ids)

    client = LLMClient(args.base_url, args.model, mode=args.mode)
    results = run_batch(
        client, items, RADIOLOGY_SYSTEM, RADIOLOGY_SCHEMA, out / "cache" / "cases.jsonl",
        max_tokens=6000, concurrency=args.concurrency, label="radiology cases",
    )
    sources = source_map(sentences, captions)
    case_rows, facts, rejected = validate_extraction(case_ids, results, sources, truncated)
    case_rows.to_parquet(out / "case_extraction.parquet", index=False)
    facts.to_parquet(out / "case_facts.parquet", index=False)
    rejected.to_parquet(out / "rejected_facts.parquet", index=False)
    verified_diagnoses = int(case_rows["final_diagnosis"].notna().sum())
    meta = {
        "model": args.model, "base_url": args.base_url, "splits": sorted(selected_splits),
        "limit": args.limit, "prompt_version": prompt_version(args.model, RADIOLOGY_SYSTEM, RADIOLOGY_SCHEMA),
        "mode": client.known_mode(RADIOLOGY_SCHEMA) or client.mode,
        "cases_requested": len(case_ids), "cases_with_errors": int(case_rows["error"].notna().sum()),
        "cases_truncated": int(case_rows["truncated"].sum()),
        "cases_with_quote_verified_final_diagnosis": verified_diagnoses, "facts_kept": len(facts),
        "facts_rejected": len(rejected), "quote_match_counts": facts["quote_match"].value_counts().to_dict(),
        "seconds": round(time.time() - started),
    }
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    rejected_reasons = rejected["reason"].value_counts().to_dict()
    fact_types = facts["fact_type"].value_counts().to_dict()
    report = [
        "# Radiology extraction",
        "",
        f"- Model: `{args.model}` via `{args.base_url}`; output mode: `{meta['mode']}`",
        f"- Cases requested: {meta['cases_requested']:,}; errors: {meta['cases_with_errors']:,}; "
        f"truncated: {meta['cases_truncated']:,}",
        f"- Cases with an exact-quote-supported final diagnosis: "
        f"{meta['cases_with_quote_verified_final_diagnosis']:,}",
        f"- Evidence-verified facts kept: {meta['facts_kept']:,}",
        f"- Facts rejected for unsupported citations: {meta['facts_rejected']:,}",
        "",
        "## Kept facts by type",
        "",
    ]
    report.extend(f"- `{name}`: {count:,}" for name, count in fact_types.items())
    report += ["", "## Rejected citation reasons", ""]
    report.extend(f"- `{name}`: {count:,}" for name, count in rejected_reasons.items())
    report += [
        "",
        "This pilot checks extraction format and quote provenance only. It does not establish "
        "clinical correctness; clinician review is still required.",
        "",
    ]
    (out / "extract_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
