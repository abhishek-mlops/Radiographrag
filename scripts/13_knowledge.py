#!/usr/bin/env python3
"""Step 13: a knowledge-retrieval baseline. For every question, passages from medical textbooks found the way
PathoGraphRAG's text channels find past cases (BM25 and MedCPT, fused by reciprocal rank); step 11 shows them
in its know and know_revise conditions.

    python3.10 scripts/13_knowledge.py --corpus-dir data/raw/medrag_textbooks/chunk \
        --benchmark-dir data/benchmark_v1 --queries-dir data/interim/10_queries \
        --out-dir data/interim/13_knowledge --splits dev,test --device cuda:0

Corpus: the MedRAG Textbooks corpus (Xiong et al., Findings of ACL 2024) as distributed: 18 medical textbooks,
Robbins and Pathoma among them, in 125,847 snippets of at most 1,000 characters
(huggingface.co/datasets/MedRAG/textbooks, chunk/*.jsonl with id, title, content). Any folder of jsonl files
with those fields works.

Retrieval uses step 10's settings, with nothing tuned:
- BM25 (step 10's class) over "title content"; the query is everything visible in the question, as for past cases.
- MedCPT: each snippet encoded as [title, content] with the step 6 article encoder; the question's chunks are
  step 10a's, from the same encoder. A snippet scores its similarity averaged over the question's chunks
  (step 10's dense "mean": a snippet is a single chunk).
- Reciprocal-rank fusion of the two lists (k = 60, each list cut at --depth); the first --top-k are kept.

Writes knowledge_<split>.parquet (case_id, rank, snippet_id, title, content, score, rank_bm25, rank_dense),
snippets.parquet with snippets_<model>.npy (reused while the corpus and model are unchanged),
knowledge_report.md and knowledge_meta.json. As a rough analogue of hit@k, the report counts how often a
passage among the first k mentions every content word of the gold diagnosis.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.retrieval import BM25, dx_tokens, query_document, rrf, top_k, wilson  # noqa: E402


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def read_corpus(folder: Path) -> pd.DataFrame:
    rows = []
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl files in {folder}")
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            content = str(r.get("content") or "").strip()
            if content:
                rows.append({"snippet_id": str(r.get("id") or f"{f.stem}_{len(rows)}"),
                             "title": str(r.get("title") or f.stem), "content": content})
    df = pd.DataFrame(rows, columns=["snippet_id", "title", "content"])
    if df["snippet_id"].duplicated().any():
        df["snippet_id"] = [f"{t}_{i}" for i, t in enumerate(df["title"])]
    return df


def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha1()
    for s, c in zip(df["snippet_id"], df["content"]):
        h.update(s.encode())
        h.update(hashlib.sha1(c.encode()).digest())
    return h.hexdigest()[:16]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-dir", required=True, type=Path, help="Folder of jsonl snippets (id, title, content)")
    p.add_argument("--benchmark-dir", required=True, type=Path)
    p.add_argument("--queries-dir", required=True, type=Path, help="Step 10a output (question chunks and embeddings)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--text-model", default="medcpt", help="Step 6 text model (toy for tests)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--depth", type=int, default=100, help="Each list's length before fusion (as in step 10)")
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--top-k", type=int, default=20, help="Passages kept per question (step 11 shows --evidence-k)")
    p.add_argument("--examples", type=int, default=5)
    args = p.parse_args()
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    # -- the corpus and its embeddings --------------------------------------------------------------------------
    corpus = read_corpus(args.corpus_dir)
    fp = fingerprint(corpus)
    print(f"Corpus: {len(corpus):,} snippets from {corpus['title'].nunique()} sources ({fp})")
    emb_path, meta_path = out / f"snippets_{args.text_model}.npy", out / "knowledge_meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if emb_path.exists() and old.get("corpus_fingerprint") == fp and old.get("text_model") == args.text_model:
        emb = np.load(emb_path)
        print(f"Snippet embeddings reused from {emb_path.name}")
    else:
        from pathographrag.encoders import ChunkEncoder
        enc = ChunkEncoder(args.text_model, device=args.device)
        print(f"Encoding {len(corpus):,} snippets with {args.text_model} on {args.device} ...")
        emb = enc.encode(corpus["content"].tolist(), corpus["title"].tolist(), batch_size=args.batch_size)
        np.save(emb_path, emb)
    corpus.to_parquet(out / "snippets.parquet", index=False)
    S = np.asarray(emb, np.float32)
    print("Building BM25 ...")
    bm25 = BM25((corpus["title"].str.replace("_", " ") + " " + corpus["content"]).tolist())

    # -- the questions -------------------------------------------------------------------------------------------
    qchunks = pd.read_parquet(args.queries_dir / "query_chunks.parquet")
    qemb = np.load(args.queries_dir / f"query_chunks_{args.text_model}.npy").astype(np.float32)
    rows_of = qchunks.groupby("case_id").indices
    ids, titles, contents = corpus["snippet_id"].to_numpy(), corpus["title"].to_numpy(), corpus["content"].to_numpy()
    snippet_tokens: dict = {}

    def mentions(i: int, gold: frozenset) -> bool:
        if i not in snippet_tokens:
            snippet_tokens[i] = dx_tokens(f"{titles[i]} {contents[i]}")
        return bool(gold) and gold <= snippet_tokens[i]

    rep = ["# Step 13 data card: knowledge retrieval (the textbook baseline)", "",
           f"Corpus: {len(corpus):,} snippets from {corpus['title'].nunique()} sources in {args.corpus_dir} "
           f"(fingerprint {fp}). Retrieval: BM25 over title and text, and {args.text_model} (snippet [title, text] "
           f"against the question's chunks, averaged), each cut at {args.depth}, fused by reciprocal rank "
           f"(k = {args.rrf_k}); {args.top_k} kept per question. Nothing was tuned.", ""]
    per_split = {}
    for split in splits:
        recs = [json.loads(x) for x in (args.benchmark_dir / f"benchmark_{split}.jsonl").read_text(encoding="utf-8")
                .splitlines() if x.strip()]
        missing = [r["case_id"] for r in recs if r["case_id"] not in rows_of]
        if missing:
            raise SystemExit(f"{split}: {len(missing):,} questions have no step 10a chunks (e.g. {missing[:3]}); "
                             f"run step 10a for this split")
        out_rows, hits = [], {1: 0, 5: 0, 10: 0}
        print(f"{split}: retrieving for {len(recs):,} questions ...")
        for n, r in enumerate(recs, 1):
            cid = r["case_id"]
            b_idx, _ = top_k(bm25.score(query_document(r)), args.depth, floor=0.0)
            q = qemb[rows_of[cid]].mean(axis=0)
            d_idx, _ = top_k(S @ q, args.depth)
            fused = rrf({"bm25": b_idx.tolist(), "dense": d_idx.tolist()}, k=args.rrf_k)
            order = sorted(fused, key=lambda i: (-fused[i], i))[:args.top_k]
            rb = {int(i): k for k, i in enumerate(b_idx, 1)}
            rd = {int(i): k for k, i in enumerate(d_idx, 1)}
            gold = dx_tokens(r["gold"]["final_diagnosis"])
            first = next((k for k, i in enumerate(order, 1) if mentions(i, gold)), None)
            for cut in hits:
                hits[cut] += first is not None and first <= cut
            for k, i in enumerate(order, 1):
                out_rows.append({"case_id": cid, "rank": k, "snippet_id": ids[i], "title": titles[i],
                                 "content": contents[i], "score": round(float(fused[i]), 6),
                                 "rank_bm25": rb.get(int(i)), "rank_dense": rd.get(int(i))})
            if n % 100 == 0 or n == len(recs):
                print(f"\r  {n:,}/{len(recs):,}", end="", flush=True)
        print()
        kn = pd.DataFrame(out_rows)
        for col in ("rank_bm25", "rank_dense"):
            kn[col] = kn[col].astype("Int64")
        kn.to_parquet(out / f"knowledge_{split}.parquet", index=False)
        nq = len(recs)
        lo, hi = wilson(hits[10], nq)
        top10 = kn[kn["rank"] <= 10]
        books = top10["title"].value_counts()
        per_split[split] = {"questions": nq, **{f"mention@{c}": hits[c] for c in hits}}
        rep += [f"## {split} ({nq:,} questions)", "",
                "| Passages | 1 | 5 | 10 |", "| --- | ---: | ---: | ---: |",
                f"| A passage mentions every content word of the gold diagnosis | {pct(hits[1], nq)} | {pct(hits[5], nq)} | "
                f"{pct(hits[10], nq)} ({100 * lo:.0f}-{100 * hi:.0f}) |", "",
                f"In both lists (BM25 and {args.text_model}) among the first 10: "
                f"{pct(int((top10['rank_bm25'].notna() & top10['rank_dense'].notna()).sum()), len(top10))} of passages.", "",
                "Sources of the first 10 passages: " + ", ".join(f"{t} {pct(c, len(top10))}" for t, c in books.head(8).items()),
                ""]
        for cid in sorted(kn["case_id"].unique())[: args.examples]:
            rec = next(r for r in recs if r["case_id"] == cid)
            rep.append(f"- **{cid}** gold: {rec['gold']['final_diagnosis']}")
            for x in kn[(kn["case_id"] == cid) & (kn["rank"] <= 3)].itertuples(index=False):
                c = str(x.content)
                rep.append(f"  {x.rank}. {x.title}: {c[:110] + '…' if len(c) > 110 else c}")
        rep.append("")
    meta = {"corpus_dir": str(args.corpus_dir), "corpus_fingerprint": fp, "snippets": len(corpus),
            "text_model": args.text_model, "depth": args.depth, "rrf_k": args.rrf_k, "top_k": args.top_k,
            "splits": per_split, "seconds": round(time.time() - t0)}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "knowledge_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
