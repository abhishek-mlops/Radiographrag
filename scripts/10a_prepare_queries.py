#!/usr/bin/env python3
"""Step 10a: read the masked benchmark questions the way the graph cases were read.

    python3.10 scripts/10a_prepare_queries.py --benchmark-dir data/benchmark_v1 \
        --out-dir data/interim/10_queries --device cuda:0

1. Extraction (needs the vLLM server): the step 5 case prompt on the visible, masked sentences and the
   step 5 caption prompt on the masked captions (withheld captions are skipped). The same prompts and
   post-processing as for the graph cases, so a question's markers and findings meet the graph's in the
   same vocabulary. Only the masked question is read: nothing from the original case. The model is also
   asked for a final diagnosis (the prompt is unchanged); its answer is never used, but how often it
   names one from the masked text is reported.
2. Text chunks of the visible sentences (placeholders removed), encoded with the step 6 text model
   (MedCPT article encoder, no title: the title would name the diagnosis).

Writes query_cases.parquet, query_markers.parquet, query_findings.parquet, query_captions.parquet,
query_image_markers.parquet, query_dropped_markers.parquet, query_chunks.parquet with
query_chunks_<model>.npy, query_report.md (counts, and agreement of the markers with those stored in
the benchmark from the unmasked extraction) and query_meta.json. Resumable: answers are cached in
<out-dir>/cache.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.extract import (  # noqa: E402
    CAPTION_SCHEMA, CAPTION_SYSTEM, CASE_SCHEMA, CASE_SYSTEM, caption_items, caption_tables, case_items, case_tables,
    error_summary,
)
from pathographrag.retrieval import query_chunks, query_images, query_sentences  # noqa: E402


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def read_records(bench: Path, splits) -> list[dict]:
    recs = []
    for s in splits:
        path = bench / f"benchmark_{s}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        recs += [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return recs


def pairs(df: pd.DataFrame) -> dict:
    """{case_id: {(marker, result)}} for positive and negative results."""
    d = df[df["result"].isin(["positive", "negative"])]
    return {c: set(zip(g["marker"], g["result"])) for c, g in d.groupby("case_id")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark-dir", required=True, type=Path, help="Folder with benchmark_<split>.jsonl")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--mode", default=None, choices=["response_format", "structured_outputs", "guided_json", "plain"])
    p.add_argument("--text-model", default="medcpt", help="Step 6 text model (toy for tests)")
    p.add_argument("--device", default="cuda", help="For the text encoder: cuda, cuda:0, cpu")
    p.add_argument("--text-batch-size", type=int, default=64)
    p.add_argument("--skip", default="", help="Comma list: extract, encode")
    args = p.parse_args()
    t0 = time.time()
    out = args.out_dir
    (out / "cache").mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    recs = read_records(args.benchmark_dir, splits)
    split_of = {r["case_id"]: r["split"] for r in recs}
    print("Questions: " + ", ".join(f"{s} {sum(r['split'] == s for r in recs):,}" for s in splits))
    meta = {"splits": splits, "n_questions": len(recs), "model": args.model, "text_model": args.text_model,
            "benchmark_dir": str(args.benchmark_dir)}
    rep = ["# Step 10a data card: questions read like graph cases", "",
           f"Questions: {len(recs):,} (" + ", ".join(f"{s} {sum(r['split'] == s for r in recs):,}" for s in splits)
           + "). Only the masked question is read.", ""]

    # -- extraction ------------------------------------------------------------------------------------
    if "extract" not in skip:
        from pathographrag.llm import LLMClient, prompt_version, run_batch
        client = LLMClient(args.base_url, args.model, mode=args.mode)
        print(f"Server: {args.base_url}, model {args.model}, vLLM {client.server_version() or 'version unknown'}")
        sents = query_sentences(recs)
        ids = [r["case_id"] for r in recs]
        items, truncated = case_items(sents, ids)
        res = run_batch(client, items, CASE_SYSTEM, CASE_SCHEMA, out / "cache" / "cases.jsonl", max_tokens=3000,
                        concurrency=args.concurrency, label="questions")
        cases, markers, findings, dropped = case_tables(sents, [k for k, _ in items], res, truncated, split_of)
        named = cases["final_diagnosis"].astype(object)
        named = named.where(~named.fillna("").astype(str).str.lower().str.contains("withheld", regex=False))
        qc = pd.DataFrame({"case_id": cases["case_id"], "split": cases["split"], "error": cases["error"],
                           "truncated": cases["truncated"], "primary_site": cases["primary_site"],
                           "n_markers": cases["n_markers"], "model_named_diagnosis": named,
                           "differentials_visible": cases["differential_diagnoses"]})
        images = query_images(recs)
        cap_items, key_by_file = caption_items(images)
        cres = run_batch(client, cap_items, CAPTION_SYSTEM, CAPTION_SCHEMA, out / "cache" / "captions.jsonl",
                         max_tokens=800, concurrency=args.concurrency, label="captions")
        cap_meta, img_markers, cap_dropped = caption_tables(images, key_by_file, cres)
        cap_meta = cap_meta.merge(images[["file", "stain_primary", "image_kind"]], on="file", how="left")
        qc.to_parquet(out / "query_cases.parquet", index=False)
        markers.to_parquet(out / "query_markers.parquet", index=False)
        findings.to_parquet(out / "query_findings.parquet", index=False)
        cap_meta.to_parquet(out / "query_captions.parquet", index=False)
        img_markers.to_parquet(out / "query_image_markers.parquet", index=False)
        pd.concat([dropped, cap_dropped], ignore_index=True).to_parquet(out / "query_dropped_markers.parquet",
                                                                         index=False)
        meta["prompt_versions"] = {"cases": prompt_version(args.model, CASE_SYSTEM, CASE_SCHEMA),
                                   "captions": prompt_version(args.model, CAPTION_SYSTEM, CAPTION_SCHEMA)}

        # agreement with the markers stored in the benchmark (step 5 on the unmasked case, visible part only)
        oracle = pd.DataFrame([{"case_id": r["case_id"], **m} for r in recs for m in r["query"]["visible_markers"]],
                              columns=["case_id", "marker", "result", "source"])
        got = pairs(pd.concat([markers[["case_id", "marker", "result"]], img_markers[["case_id", "marker", "result"]]]))
        ref = pairs(oracle)
        tp = sum(len(got.get(c, set()) & ref.get(c, set())) for c in ids)
        n_got, n_ref = sum(len(v) for v in got.values()), sum(len(v) for v in ref.values())
        with_m = sum(bool(got.get(c)) for c in ids)
        n_named = int(named.notna().sum())
        n_err = int(cases["error"].notna().sum())
        rep += ["## Extraction (step 5 prompts on the masked question)", "",
                f"- Questions read: {len(cases):,}; errors: {n_err:,}; truncated: {int(cases['truncated'].sum()):,}",
                f"- Captions read: {len(cap_items):,} distinct (withheld captions skipped); errors: "
                f"{int(cap_meta['error'].notna().sum()) if len(cap_meta) else 0:,}",
                f"- Marker results kept: {len(markers):,} from the text, {len(img_markers):,} from captions; "
                f"questions with at least one positive or negative result: {with_m:,} ({pct(with_m, len(ids))})",
                f"- Microscopic findings: {len(findings):,}; caption findings: "
                f"{int(cap_meta['findings'].map(len).sum()) if len(cap_meta) else 0:,}",
                f"- Primary site stated: {int(qc['primary_site'].notna().sum()):,} ({pct(int(qc['primary_site'].notna().sum()), len(qc))})",
                f"- Agreement with the benchmark's stored markers (unmasked extraction, visible sentences and captions; "
                f"marker and result): precision {pct(tp, n_got)}, recall {pct(tp, n_ref)} ({tp:,} shared, "
                f"{n_got:,} here, {n_ref:,} stored)",
                f"- The model named a final diagnosis from the masked text in {n_named:,} questions "
                f"({pct(n_named, len(qc))}); never used, listed below as a leak signal to look at", ""]
        errs = error_summary(cases["error"])
        if errs:
            rep += ["Errors:", "", *[f"- {e}" for e in errs], ""]
        if n_named:
            gold = {r["case_id"]: r["gold"]["final_diagnosis"] for r in recs}
            ex = qc[named.notna()].head(15)
            rep += ["| Question | Model's diagnosis (masked text) | Gold |", "| --- | --- | --- |"]
            rep += [f"| {c} | {str(d).replace('|', '/')[:80]} | {str(gold.get(c)).replace('|', '/')[:80]} |"
                    for c, d in zip(ex["case_id"], ex["model_named_diagnosis"])]
            rep.append("")

    # -- chunks and dense encoding -----------------------------------------------------------------------
    chunks = query_chunks(recs)
    chunks.to_parquet(out / "query_chunks.parquet", index=False)
    rep += ["## Text chunks", "", f"- Chunks: {len(chunks):,} for {chunks['case_id'].nunique():,} questions "
            f"(median {int(chunks.groupby('case_id').size().median()) if len(chunks) else 0} per question)"]
    if "encode" not in skip:
        from pathographrag.encoders import ChunkEncoder
        enc = ChunkEncoder(args.text_model, device=args.device)
        emb = enc.encode(chunks["text"].tolist(), None, batch_size=args.text_batch_size)
        np.save(out / f"query_chunks_{args.text_model}.npy", emb)
        meta["text_encoder"] = enc.metadata()
        rep.append(f"- Encoded with {enc.spec['name']} ({enc.dim} dimensions, no title)")
    rep.append("")

    meta["seconds"] = round(time.time() - t0)
    (out / "query_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "query_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
