#!/usr/bin/env python3
"""Step 5: extract markers, findings and diagnoses with the LLM served by vLLM.

Pilot first (a few hundred items, to check speed and output):
    python3.10 scripts/05_extract.py --selection-dir data/interim/01_pathology \
        --text-dir data/interim/04_text --split-dir data/interim/02_split \
        --out-dir data/interim/05_extract --limit 200

Full run (resumable: re-running skips finished items and retries failed ones):
    python3.10 scripts/05_extract.py ... (same, without --limit)

Writes caption_extraction.parquet, image_markers.parquet (one row per image x marker),
case_extraction.parquet, case_markers.parquet, case_findings.parquet, the
*_dropped_markers.parquet tables (entries rejected as not a marker result, with the
reason) and extract_report.md. Raw model answers are kept in <out-dir>/cache/*.jsonl.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.extract import (  # noqa: E402
    CAPTION_SCHEMA, CAPTION_SYSTEM, CASE_SCHEMA, CASE_SYSTEM, caption_items, caption_tables, case_items, case_tables,
    error_summary,
)
from pathographrag.llm import LLMClient, prompt_version, run_batch  # noqa: E402


def sample_keys(keys, limit, salt="pilot"):
    """Deterministic pseudo-random subset (stable across runs, so a pilot can be resumed)."""
    if not limit:
        return list(keys)
    return sorted(keys, key=lambda k: hashlib.md5(f"{salt}{k}".encode()).hexdigest())[:limit]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection-dir", required=True, type=Path)
    p.add_argument("--text-dir", required=True, type=Path)
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--tasks", default="captions,cases", help="captions, cases or both")
    p.add_argument("--splits", default="graph,dev,test")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=None, help="Pilot: only this many captions and cases")
    p.add_argument("--mode", default=None, choices=["response_format", "structured_outputs", "guided_json", "plain"],
                   help="Force a structured-output mode instead of probing")
    args = p.parse_args()
    tasks = {t.strip() for t in args.tasks.split(",")}
    splits = {s.strip() for s in args.splits.split(",")}
    out = args.out_dir
    (out / "cache").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    images = pd.read_parquet(args.selection_dir / "pathology_images.parquet")
    img_split = pd.read_parquet(args.split_dir / "image_split.parquet").set_index("file")["split"]
    images["split"] = images["file"].map(img_split)
    images = images[images["split"].isin(splits)]
    sentences = pd.read_parquet(args.text_dir / "sentences.parquet")
    case_split = pd.read_parquet(args.split_dir / "case_split.parquet").set_index("case_id")["split"].to_dict()

    client = LLMClient(args.base_url, args.model, mode=args.mode)
    version = client.server_version()
    print(f"Server: {args.base_url}, model {args.model}, vLLM {version or 'version unknown'}, "
          f"context {client.context_length() or 'unknown'} tokens")
    modes, body = {}, []
    meta = {"model": args.model, "server_version": version, "context_length": client.context_length(),
            "limit": args.limit, "prompt_versions": {}, "modes": modes, "skipped_modes": {}}

    def marker_lines(markers: pd.DataFrame, dropped: pd.DataFrame, where: str) -> list[str]:
        n = len(markers)
        qm = markers["quote_match"].value_counts() if n else pd.Series(dtype=int)
        lines = [f"- Marker results kept: {n:,} (by type: "
                 + (", ".join(f"{k} {v:,}" for k, v in markers["marker_type"].value_counts().items()) or "none") + ")",
                 f"- Quote found in the {where}: exact {pct(int(qm.get('exact', 0)), n)}, approximate "
                 f"{pct(int(qm.get('approximate', 0)), n)}, not found {pct(int(qm.get('none', 0)), n)}",
                 f"- Results: " + (", ".join(f"{k} {v:,}" for k, v in markers["result"].value_counts().items()) or "none"),
                 f"- Dropped as not a marker result: {len(dropped):,}"
                 + (" (" + ", ".join(f"{k} {v:,}" for k, v in dropped["reason"].value_counts().items()) + ")"
                    if len(dropped) else "")]
        return lines

    def top_markers(markers: pd.DataFrame, title: str) -> list[str]:
        if not len(markers):
            return []
        top = markers.groupby(["marker", "result"]).size().unstack(fill_value=0)
        top["total"] = top.sum(axis=1)
        top = top.sort_values("total", ascending=False).head(25)
        cols = [c for c in ["positive", "negative", "equivocal", "not_stated"] if c in top.columns]
        types = markers.groupby("marker")["marker_type"].first()
        out = [title, "", "| Marker | Type | " + " | ".join(cols) + " |", "| --- | --- |" + " ---: |" * len(cols)]
        out += [f"| {m} | {types[m]} | " + " | ".join(f"{int(r[c]):,}" for c in cols) + " |" for m, r in top.iterrows()]
        return out + [""]

    def record_mode(label, schema, res):
        """Modes as stored with each answer (answers cached by an earlier run keep the mode they were made with)."""
        counts = pd.Series([r.get("mode") or "unknown" for r in res.values()]).value_counts()
        if len(counts):
            modes[label] = " + ".join(f"{m} ({n:,})" for m, n in counts.items()) if len(counts) > 1 else counts.index[0]
        if client.known_mode(schema):
            meta["skipped_modes"][label] = client.skipped_modes(schema)

    if "captions" in tasks:
        items, key_by_file = caption_items(images)
        keep = set(sample_keys([k for k, _ in items], args.limit))
        items = [it for it in items if it[0] in keep]
        imgs = images[images["file"].map(key_by_file).isin(keep)]
        res = run_batch(client, items, CAPTION_SYSTEM, CAPTION_SCHEMA, out / "cache" / "captions.jsonl",
                        max_tokens=800, concurrency=args.concurrency, label="captions")
        record_mode("captions", CAPTION_SCHEMA, res)
        cap_meta, img_markers, cap_dropped = caption_tables(imgs, key_by_file, res)
        cap_meta["split"] = cap_meta["file"].map(img_split)
        cap_meta.to_parquet(out / "caption_extraction.parquet", index=False)
        img_markers.to_parquet(out / "image_markers.parquet", index=False)
        cap_dropped.to_parquet(out / "caption_dropped_markers.parquet", index=False)
        meta["prompt_versions"]["captions"] = prompt_version(args.model, CAPTION_SYSTEM, CAPTION_SCHEMA)
        n, errs = len(cap_meta), int(cap_meta["error"].notna().sum())
        with_m = int((cap_meta["n_markers"] > 0).sum())
        body += ["## Captions", "",
                 f"- Images: {n:,} ({len(items):,} distinct captions); errors: {errs:,}",
                 f"- Images with at least one marker result: {with_m:,} ({pct(with_m, n)})",
                 *marker_lines(img_markers, cap_dropped, "caption"),
                 f"- Captions describing another modality: "
                 f"{int(cap_meta['describes_other_modality'].fillna(False).astype(bool).sum()):,}",
                 "- Stains named (most frequent): " + (", ".join(
                     f"{k} {v:,}" for k, v in cap_meta.drop_duplicates("caption_key")["stains"].explode().dropna()
                     .value_counts().head(10).items()) or "none"), ""]
        errs_list = error_summary(cap_meta.drop_duplicates("caption_key")["error"])
        if errs_list:
            body += ["Caption errors:", "", *[f"- {e}" for e in errs_list], ""]
        body += top_markers(img_markers, "Most frequent markers in captions:")

    if "cases" in tasks:
        case_ids = sorted({c for c, s in case_split.items() if s in splits}
                          & set(images["case_id"]) & set(sentences["case_id"]))
        case_ids = sample_keys(case_ids, args.limit)
        items, truncated = case_items(sentences, case_ids)
        res = run_batch(client, items, CASE_SYSTEM, CASE_SCHEMA, out / "cache" / "cases.jsonl",
                        max_tokens=3000, concurrency=args.concurrency, label="cases")
        record_mode("cases", CASE_SCHEMA, res)
        cases, case_markers, case_findings, case_dropped = case_tables(
            sentences, [k for k, _ in items], res, truncated, case_split)
        cases.to_parquet(out / "case_extraction.parquet", index=False)
        case_markers.to_parquet(out / "case_markers.parquet", index=False)
        case_findings.to_parquet(out / "case_findings.parquet", index=False)
        case_dropped.to_parquet(out / "case_dropped_markers.parquet", index=False)
        meta["prompt_versions"]["cases"] = prompt_version(args.model, CASE_SYSTEM, CASE_SCHEMA)
        n, errs = len(cases), int(cases["error"].notna().sum())
        stated = int(cases["diagnosis_stated"].sum())
        n_tag = int(cases["diagnosis_sentences_model"].map(len).sum())
        n_kept = int(cases["diagnosis_sentences"].map(len).sum())
        extra = cases.apply(lambda r: len(set(r["diagnosis_mentions"]) - set(r["diagnosis_sentences_model"])), axis=1)
        no_mention = int((cases["diagnosis_stated"] & ~cases["diagnosis_in_text"]).sum())
        body += ["## Cases", "",
                 f"- Cases: {n:,}; errors: {errs:,}; truncated (over 45,000 characters): {int(cases['truncated'].sum()):,}",
                 f"- Final diagnosis stated: {stated:,} ({pct(stated, n)}); of these not found named in the text: "
                 f"{no_mention:,}",
                 f"- Veterinary cases (animal patients): {int(cases['veterinary'].sum()):,}",
                 f"- Diagnosis sentences tagged by the model: {n_tag:,}; kept (they name the diagnosis): {n_kept:,}; "
                 f"left visible (evidence only): {n_tag - n_kept:,}",
                 f"- Other sentences naming the diagnosis, added to the mask: {int(extra.sum()):,} in "
                 f"{int((extra > 0).sum()):,} cases",
                 *marker_lines(case_markers, case_dropped, "case text"),
                 f"- Microscopic findings: {len(case_findings):,}", ""]
        errs_list = error_summary(cases["error"])
        if errs_list:
            body += ["Case errors:", "", *[f"- {e}" for e in errs_list], ""]
        body += ["Benchmark eligibility by split (eligible: diagnosis stated, named in the text, human patient):", "",
                 "| Split | Cases | Diagnosis stated | Named in text | Veterinary | Eligible | of which pathology-based |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for sp in ("graph", "dev", "test"):
            c = cases[cases["split"] == sp]
            if len(c):
                body.append(f"| {sp} | {len(c):,} | {int(c['diagnosis_stated'].sum()):,} | "
                            f"{int((c['diagnosis_stated'] & c['diagnosis_in_text']).sum()):,} | "
                            f"{int(c['veterinary'].sum()):,} | {int(c['benchmark_eligible'].sum()):,} | "
                            f"{int((c['benchmark_eligible'] & c['pathology_based']).sum()):,} |")
        body.append("")
        test = cases[cases["split"] == "test"]
        if len(test):
            elig = int(test["benchmark_eligible"].sum())
            note = "" if not args.limit else f" in this pilot sample; about {elig / len(test):.0%} of all test cases"
            body += [f"Test cases usable for the benchmark: {elig:,}{note} (target at least 500).", ""]
        basis = cases["diagnosis_basis"].fillna("not stated").value_counts()
        body += ["Diagnosis basis: " + ", ".join(f"{k} {v:,}" for k, v in basis.items()), ""]
        body += top_markers(case_markers, "Most frequent markers in case texts:")

    mode_text = ", ".join(f"{t} via {m}" for t, m in modes.items()) or "none run"
    skipped = [f"{t}: {note}" for t, notes in meta["skipped_modes"].items() for note in notes]
    report = ["# Step 5 data card: extraction", "",
              f"Model `{args.model}` at {args.base_url} (vLLM {version or 'version unknown'}); structured output: "
              f"{mode_text}; temperature 0. Splits: {', '.join(sorted(splits))}."
              + (f" **Pilot: limited to {args.limit} captions and {args.limit} cases.**" if args.limit else ""), ""]
    if skipped:
        report += ["Structured-output modes tried and skipped:", "", *[f"- {x}" for x in skipped], ""]
    report += body
    meta["seconds"] = round(time.time() - t0)
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "extract_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
