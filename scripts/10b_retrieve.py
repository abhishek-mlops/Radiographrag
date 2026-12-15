#!/usr/bin/env python3
"""Step 10b: retrieve similar graph cases for every benchmark question and score the retrieval.

    python3.10 scripts/10b_retrieve.py --benchmark-dir data/benchmark_v1 \
        --queries-dir data/interim/10_queries --graph-dir data/interim/07_graph \
        --encode-dir data/interim/06_encode \
        --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
        --mesh-cache data/interim/07_graph/mesh_cache --out-dir data/interim/10_retrieval --splits dev

CPU only, no LLM. Tune on dev; run test once, at the end, with the settings chosen on dev.

The knowledge base is the graph split (step 7): cases with a final diagnosis, human patients. Four
retrievers (graph, image, bm25, dense; see pathographrag/retrieval.py) each give their top --top-k
cases; reciprocal-rank fusion (--rrf-k) joins them, cases whose markers contradict the question more
than they agree are demoted (--demote), and at most --cap cases per diagnosis stay in the first 10.

A retrieved case is a hit when a pathologist would accept its final diagnosis as the gold one, and
"related" when close (rules in DiagnosisMatcher; checked by hand with step 10d). Reported per list: hit@1, @5,
@10 and MRR@10 (same diagnosis), related hit@10, recall@100, and the share of questions whose gold
diagnosis exists in the knowledge base at all (the ceiling); by subgroup (pathology-based, marker-named
diagnoses, with images, gold in the knowledge base); and fusion without each retriever. "graph
(stored markers)" uses the markers step 9 stored from the unmasked extraction instead of re-reading
the masked question: an upper bound for the extraction step.

Two dense lists are kept: the mean over question chunks (the default in the fusion) and the best
question chunk (--dense-agg max). Leak signal: the step 5 extractor, asked on the masked question,
sometimes names a final diagnosis; when it names the gold, the question is in a separate subgroup
(sensitivity analysis), and leak_signal_<split>.csv lists every case with whether the words are visible.

Writes fused_<split>.parquet (the final list, top --top-k, with each retriever's rank: the input of the
answer step), runs_<split>.parquet (every list; step 10c re-fuses it to tune the weights),
eval_<split>.parquet (first-hit ranks per question and list), leak_signal_<split>.csv,
review_matcher_<split>.csv (a blind sheet of --review-n retrieved pairs, a third of each automatic level,
to mark same / related / other by hand; the automatic answers and rules are in the _key file),
retrieval_report.md and retrieval_meta.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.graph import consolidate_markers, finding_key, read_graph  # noqa: E402
from pathographrag.retrieval import (  # noqa: E402
    BM25, RETRIEVERS, DenseRetriever, DiagnosisMatcher, GraphRetriever, ImageRetriever, KnowledgeBase,
    diversity_cap, first_hit, fuse, query_document, top_k, wilson, words_visible,
)

LABELS = {"graph": "graph", "graph_oracle": "graph (stored markers)", "image": "image", "bm25": "bm25",
          "dense": "dense (mean over question chunks)", "dense_max": "dense (best question chunk)",
          "rrf": "RRF of the four", "rrf_demote": "+ contradiction demotion",
          "final": "+ diversity cap (final)"}


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def as_list(x):
    return list(x) if isinstance(x, (list, tuple, np.ndarray)) else []


def parse_weights(text: str) -> dict:
    out = {r: 1.0 for r in RETRIEVERS}
    for part in (text or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


def marker_dict(rows: pd.DataFrame) -> dict:
    """{case_id: {marker: consolidated result}}"""
    if not len(rows):
        return {}
    c = consolidate_markers(rows.assign(marker_type=rows.get("marker_type", "ihc"), source=rows.get("source", "x")))
    return {cid: dict(zip(g["marker"], g["result"])) for cid, g in c.groupby("case_id")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark-dir", required=True, type=Path)
    p.add_argument("--queries-dir", required=True, type=Path, help="Step 10a output")
    p.add_argument("--graph-dir", required=True, type=Path, help="Step 7 output")
    p.add_argument("--encode-dir", required=True, type=Path, help="Step 6 output (embeddings of all images)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--splits", default="dev")
    p.add_argument("--image-model", default="conch")
    p.add_argument("--text-model", default="medcpt")
    p.add_argument("--mesh-desc", type=Path, default=None)
    p.add_argument("--mesh-supp", type=Path, default=None)
    p.add_argument("--mesh-cache", type=Path, default=None, help="Step 7's mesh_cache folder (fast)")
    p.add_argument("--top-k", type=int, default=100, help="Cases kept per retriever and in the final list")
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--weights", default="", help="RRF weights, e.g. graph=1,image=1,bm25=1,dense=1")
    p.add_argument("--demote", type=float, default=0.5, help="Score factor for contradicting cases (1 = off)")
    p.add_argument("--cap", type=int, default=2, help="Cases per diagnosis in the first 10 (0 = off)")
    p.add_argument("--dense-agg", default="mean", choices=["mean", "max"],
                   help="Which dense list enters the fusion: mean or best over question chunks")
    p.add_argument("--review-n", type=int, default=60, help="Retrieved pairs in the scorer review sheet (dev only)")
    p.add_argument("--review-exclude", action="append", default=[], type=Path,
                   help="A scorer sheet reviewed before: its questions are not drawn again (repeatable)")
    p.add_argument("--include-undiagnosed", action="store_true", help="Also retrieve graph cases without a diagnosis")
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    weights = parse_weights(args.weights)
    demote = None if args.demote >= 1 else args.demote

    # -- knowledge base -----------------------------------------------------------------------------------
    print("Reading the graph ...")
    graph = read_graph(args.graph_dir)
    graph["case_markers"] = pd.read_parquet(args.graph_dir / "case_marker_summary.parquet")
    gmeta = json.loads((args.graph_dir / "graph_meta.json").read_text()) if (args.graph_dir / "graph_meta.json").exists() else {}
    kb = KnowledgeBase(graph, include_undiagnosed=args.include_undiagnosed)
    print(f"  knowledge base: {kb.n:,} cases, {len(kb.images):,} images, {len(kb.chunks):,} chunks")
    vocab = organ_linker = None
    if args.mesh_desc:
        from pathographrag.mesh import ANATOMY_BRANCHES, MeshLinker, MeshVocab
        print("Reading MeSH ...")
        vocab = MeshVocab.from_files(args.mesh_desc, args.mesh_supp, cache_dir=args.mesh_cache or out / "mesh_cache")
        organ_linker = MeshLinker(vocab.entries(ANATOMY_BRANCHES, with_supplementary=False), vocab.name,
                                  kind="organ", depths=vocab.depths())

    print("Building the retrievers ...")
    graph_r = GraphRetriever(kb, organ_parents=vocab.parents if vocab is not None else None)
    img_col = "emb_row" if gmeta.get("image_model", args.image_model) == args.image_model else f"emb_row_{args.image_model}"
    if img_col not in kb.images:
        raise SystemExit(f"the graph has no {args.image_model} image rows ({img_col}); rebuild step 7 with "
                         f"--alt-encode {args.image_model}=<dir>")
    image_r = ImageRetriever(kb, np.load(args.encode_dir / f"images_{args.image_model}.npy", mmap_mode="r"), img_col)
    if gmeta.get("text_model", args.text_model) != args.text_model:
        raise SystemExit(f"the graph's chunk rows are {gmeta.get('text_model')}, not {args.text_model}")
    dense_r = DenseRetriever(kb, np.load(args.encode_dir / f"chunks_{args.text_model}.npy", mmap_mode="r"))
    bm25 = BM25(kb.documents())
    print(f"  bm25 vocabulary {len(bm25.vocab):,} terms; dense {len(dense_r.cases):,} cases with chunks; "
          f"images {len(image_r.case):,}")

    # -- questions ---------------------------------------------------------------------------------------
    q = args.queries_dir
    recs = []
    for s in splits:
        recs += [json.loads(x) for x in (args.benchmark_dir / f"benchmark_{s}.jsonl").read_text(encoding="utf-8")
                 .splitlines() if x.strip()]
    qcases = pd.read_parquet(q / "query_cases.parquet").set_index("case_id")
    qm = pd.concat([pd.read_parquet(q / "query_markers.parquet"), pd.read_parquet(q / "query_image_markers.parquet")],
                   ignore_index=True)
    markers = marker_dict(qm)
    oracle = marker_dict(pd.DataFrame([{"case_id": r["case_id"], **m} for r in recs for m in r["query"]["visible_markers"]],
                                      columns=["case_id", "marker", "result", "source"]))
    qf = pd.read_parquet(q / "query_findings.parquet")
    qcap = pd.read_parquet(q / "query_captions.parquet")
    findings = {c: {finding_key(t) for t in g["text"]} - {None} for c, g in qf.groupby("case_id")}
    for c, items in zip(qcap["case_id"], qcap["findings"]):
        findings.setdefault(c, set()).update({finding_key(t) for t in as_list(items)} - {None})
    cap_site = qcap.dropna(subset=["site"]).groupby("case_id")["site"].first().to_dict() if len(qcap) else {}
    qchunks = pd.read_parquet(q / "query_chunks.parquet")
    qemb = np.load(q / f"query_chunks_{args.text_model}.npy").astype(np.float32)
    chunk_rows = qchunks.groupby("case_id").indices
    img_emb = np.load(args.encode_dir / f"images_{args.image_model}.npy", mmap_mode="r")
    missing = [r["case_id"] for r in recs if r["case_id"] not in qcases.index]
    if missing:
        raise SystemExit(f"{len(missing):,} questions were not read by step 10a (e.g. {missing[:3]}); run it for "
                         f"these splits")

    matcher = DiagnosisMatcher(kb, vocab, site_linker=organ_linker)
    ids = np.array(kb.ids)
    run_rows, fused_rows, eval_rows, facts, leak_rows = [], [], [], [], []
    print(f"Retrieving for {len(recs):,} questions ...")
    for n, rec in enumerate(recs, 1):
        cid = rec["case_id"]
        site_text = qcases.at[cid, "primary_site"] if pd.notna(qcases.at[cid, "primary_site"]) else cap_site.get(cid)
        hit = organ_linker.link(site_text) if organ_linker is not None and site_text else None
        site = hit["ui"] if hit else None
        mk, fk = markers.get(cid, {}), findings.get(cid, set())
        lists, scores = {}, {}
        s, agree, contra = graph_r.score(mk, fk, site)
        lists["graph"], scores["graph"] = top_k(s, args.top_k, floor=0)
        so, _, _ = graph_r.score(oracle.get(cid, {}), fk, site)
        lists["graph_oracle"], scores["graph_oracle"] = top_k(so, args.top_k, floor=0)
        vecs = [(img_emb[im[f"emb_row_{args.image_model}"]], im.get("image_kind"), im.get("stain_primary"))
                for im in rec["query"]["images"] if im.get(f"emb_row_{args.image_model}", -1) >= 0]
        lists["image"], scores["image"] = top_k(image_r.score(vecs), args.top_k)
        lists["bm25"], scores["bm25"] = top_k(bm25.score(query_document(rec)), args.top_k, floor=0)
        rows = chunk_rows.get(cid)
        dsc = dense_r.scores(qemb[rows] if rows is not None else qemb[:0])
        mean_max = {"dense_mean": top_k(dsc["mean"], args.top_k), "dense_max": top_k(dsc["max"], args.top_k)}
        lists["dense"], scores["dense"] = mean_max["dense_mean"]
        lists["dense_max"], scores["dense_max"] = mean_max["dense_max"]
        ranked = {r: [ids[i] for i in lists[r]] for r in RETRIEVERS}
        if args.dense_agg == "max":
            ranked["dense"] = [ids[i] for i in lists["dense_max"]]
        ag = {c: int(agree[kb.index[c]]) for r in RETRIEVERS for c in ranked[r]}
        co = {c: int(contra[kb.index[c]]) for r in RETRIEVERS for c in ranked[r]}
        named = {"graph": ranked["graph"], "graph_oracle": [ids[i] for i in lists["graph_oracle"]],
                 "image": ranked["image"], "bm25": ranked["bm25"], "dense": [ids[i] for i in lists["dense"]],
                 "dense_max": [ids[i] for i in lists["dense_max"]]}
        fused, fscore = fuse(ranked, args.rrf_k, weights, demote=None)
        named["rrf"] = fused[:args.top_k]
        fused_d, fscore_d = fuse(ranked, args.rrf_k, weights, ag, co, demote)
        named["rrf_demote"] = fused_d[:args.top_k]
        final = diversity_cap(fused_d, kb.dx_key, args.cap)[:args.top_k]
        named["final"] = final
        for r in RETRIEVERS:
            sub = {k: v for k, v in ranked.items() if k != r}
            f_, _ = fuse(sub, args.rrf_k, weights, ag, co, demote)
            named[f"without_{r}"] = diversity_cap(f_, kb.dx_key, args.cap)[:args.top_k]

        scores["rrf"] = [fscore[c] for c in named["rrf"]]
        scores["rrf_demote"] = [fscore_d[c] for c in named["rrf_demote"]]
        scores["final"] = [fscore_d[c] for c in final]
        gold = matcher.gold(rec)
        full, same = {}, {}

        def level(case, rank):
            """Same / related / other for the first 10 places; deeper only same or not (cheaper)."""
            if case in full:
                return full[case][0]
            if rank <= 10:
                full[case] = matcher.explain(gold, case)
                return full[case][0]
            if case not in same:
                same[case] = matcher.same(gold, case)
            return 2 if same[case] else 0

        said = qcases.at[cid, "model_named_diagnosis"] if "model_named_diagnosis" in qcases else None
        said = str(said) if isinstance(said, str) and said.strip() else None

        ev = {"case_id": cid, "split": rec["split"], "pathology_based": bool(rec["gold"].get("pathology_based")),
              "marker_named": bool(rec["gold"].get("marker_named")), "has_images": bool(vecs),
              "gold_in_kb": matcher.in_kb(gold), "n_markers": sum(v in ("positive", "negative") for v in mk.values()),
              "n_findings": len(fk), "site_linked": site is not None,
              "extractor_named": said is not None, "extractor_named_gold": matcher.names_gold(gold, said),
              "named_words_visible": bool(said) and words_visible(said, query_document(rec))}
        if said:
            leak_rows.append({"case_id": cid, "split": rec["split"], "gold": rec["gold"]["final_diagnosis"],
                              "model_named_diagnosis": said, "names_gold": ev["extractor_named_gold"],
                              "words_visible": ev["named_words_visible"]})
        for name, items in named.items():
            lv = [level(c, i) for i, c in enumerate(items, 1)]
            ev[f"{name}_n"] = len(items)
            ev[f"{name}_same"] = first_hit(lv, 2)
            ev[f"{name}_related"] = first_hit(lv[:10], 1)
            if name in LABELS:
                sc = scores[name]
                run_rows += [(cid, name, i, c, lv[i - 1], float(sc[i - 1])) for i, c in enumerate(items, 1)]
        eval_rows.append(ev)
        pos = {r: {c: i for i, c in enumerate(ranked[r], 1)} for r in RETRIEVERS}
        for i, c in enumerate(final, 1):
            fused_rows.append({"case_id": cid, "rank": i, "kb_case_id": c, "score": round(fscore_d[c], 6),
                               **{f"rank_{r}": pos[r].get(c) for r in RETRIEVERS},
                               "n_agree": ag.get(c, 0), "n_contra": co.get(c, 0), "diagnosis": kb.text.get(c),
                               "diagnosis_node": kb.dx_key.get(c), "level": level(c, i),
                               "rule": full[c][1] if c in full else ("same" if level(c, i) == 2 else "")})
        facts.append({"case_id": cid, "site": site_text, "site_ui": site})
        if n % 100 == 0 or n == len(recs):
            print(f"\r  {n:,}/{len(recs):,} ({n / max(time.time() - t0, 1e-6):.1f}/s)", end="", flush=True)
    print()

    runs = pd.DataFrame(run_rows, columns=["case_id", "list", "rank", "kb_case_id", "level", "score"])
    ev, fz = pd.DataFrame(eval_rows), pd.DataFrame(fused_rows)
    for col in fz.columns:
        if col.startswith("rank_"):
            fz[col] = fz[col].astype("Int64")
    for s in splits:
        runs[runs["case_id"].isin(set(ev.loc[ev["split"] == s, "case_id"]))].to_parquet(out / f"runs_{s}.parquet", index=False)
        fz[fz["case_id"].isin(set(ev.loc[ev["split"] == s, "case_id"]))].to_parquet(out / f"fused_{s}.parquet", index=False)
        ev[ev["split"] == s].to_parquet(out / f"eval_{s}.parquet", index=False)
        lk = pd.DataFrame(leak_rows, columns=["case_id", "split", "gold", "model_named_diagnosis", "names_gold",
                                              "words_visible"])
        lk[lk["split"] == s].to_csv(out / f"leak_signal_{s}.csv", index=False, encoding="utf-8-sig")

    # -- a blind sheet to check the automatic scorer by hand ----------------------------------------------------
    node_name = dict(zip(graph["nodes"]["Diagnosis"]["diagnosis"], graph["nodes"]["Diagnosis"]["name"])) \
        if "Diagnosis" in graph["nodes"] else {}
    gold_of = {r["case_id"]: r["gold"] for r in recs}
    seen = set()
    for f in args.review_exclude:
        seen |= set(pd.read_csv(f, encoding="utf-8-sig")["question_id"])
    pairs = fz[(fz["rank"] <= 10) & fz["case_id"].isin(set(ev.loc[ev["split"] == splits[0], "case_id"]) - seen)] \
        .drop_duplicates(["case_id", "kb_case_id"])
    per = max(args.review_n // 3, 1) if args.review_n else 0
    chosen, used = [], set()
    for lv in (2, 1, 0):                                   # a third per automatic level, one pair per question
        g = pairs[pairs["level"] == lv].sample(frac=1, random_state=args.seed)
        got = 0
        for i, q_ in zip(g.index, g["case_id"]):
            if got >= per:
                break
            if q_ not in used:
                chosen.append(i)
                used.add(q_)
                got += 1
    pick = pairs.loc[chosen].sample(frac=1, random_state=args.seed).reset_index(drop=True)   # levels mixed
    sheet = pd.DataFrame({
        "review_id": [f"M{i + 1:03d}" for i in range(len(pick))], "question_id": pick["case_id"],
        "gold_diagnosis": [gold_of[c]["final_diagnosis"] for c in pick["case_id"]],
        "gold_mesh": ["; ".join(x["mesh_name"] or "(not linked)" for x in gold_of[c].get("concepts") or [])
                      for c in pick["case_id"]],
        "retrieved_case": pick["kb_case_id"], "retrieved_diagnosis": pick["diagnosis"],
        "retrieved_mesh": ["; ".join(node_name.get(u, u) for u in kb.dx_nodes.get(c, [])) or "(not linked)"
                           for c in pick["kb_case_id"]],
        "human": "", "notes": ""})
    sheet.to_csv(out / f"review_matcher_{splits[0]}.csv", index=False, encoding="utf-8-sig")
    key = sheet[["review_id"]].assign(auto=pick["level"].map({2: "same", 1: "related", 0: "other"}).values,
                                      rule=pick["rule"].values)
    key.to_csv(out / f"review_matcher_{splits[0]}_key.csv", index=False, encoding="utf-8-sig")

    # -- report --------------------------------------------------------------------------------------------
    def metrics(df, name):
        same, rel, nn = df[f"{name}_same"], df[f"{name}_related"], len(df)
        hit = lambda k: int((same.notna() & (same <= k)).sum())  # noqa: E731
        mrr = float((1.0 / same.where(same <= 10)).fillna(0).sum() / nn) if nn else float("nan")
        return {"n": nn, "cov": int((df[f"{name}_n"] > 0).sum()), "h1": hit(1), "h5": hit(5), "h10": hit(10),
                "mrr": mrr, "rel10": int((rel.notna() & (rel <= 10)).sum()), "r100": int(same.notna().sum())}

    def row(label, m, ci=False):
        lo, hi = wilson(m["h10"], m["n"])
        c = f" ({100 * lo:.0f}-{100 * hi:.0f})" if ci and m["n"] else ""
        return (f"| {label} | {pct(m['cov'], m['n'])} | {pct(m['h1'], m['n'])} | {pct(m['h5'], m['n'])} | "
                f"{pct(m['h10'], m['n'])}{c} | {m['mrr']:.3f} | {pct(m['rel10'], m['n'])} | {pct(m['r100'], m['n'])} |")

    head = ["| List | Coverage | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Related hit@10 | Recall@100 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rep = ["# Step 10b data card: retrieval", "",
           f"Knowledge base: {kb.n:,} graph cases with a final diagnosis (human patients), {len(image_r.case):,} images "
           f"with an embedding ({args.image_model}), {len(dense_r.cases):,} cases with text chunks ({args.text_model}). "
           f"Fusion: RRF k={args.rrf_k}, weights " + ", ".join(f"{k} {v:g}" for k, v in weights.items())
           + f"; dense {args.dense_agg}; demotion {'off' if demote is None else demote}; cap {args.cap or 'off'} per diagnosis in the first 10; "
           f"top {args.top_k}. MeSH: {'yes' if vocab is not None else 'no (text matching only, no site linking)'}.", "",
           "A hit: a retrieved case a pathologist would accept as the gold diagnosis (the same or a more specific "
           "MeSH concept, every content word of the gold, or the same concept at another site; never with a "
           "different grade, differentiation, behaviour or invasion, and not through a secondary part). Related: a "
           "broader name, a close MeSH relative or sibling (not under umbrellas such as Carcinoma), a secondary part, "
           "or a shared disease stem. Rules in pathographrag/retrieval.py (DiagnosisMatcher). Coverage: questions "
           "for which the list is not empty.", ""]
    for s in splits:
        d = ev[ev["split"] == s]
        if not len(d):
            continue
        nk = int(d["gold_in_kb"].sum())
        rep += [f"## {s} ({len(d):,} questions)", "",
                f"- Gold diagnosis present in the knowledge base (same diagnosis): {nk:,} ({pct(nk, len(d))}): "
                f"the ceiling for a hit at any depth",
                f"- Questions with a positive or negative marker result: {int((d['n_markers'] > 0).sum()):,} "
                f"({pct(int((d['n_markers'] > 0).sum()), len(d))}; median {d['n_markers'].median():.0f}); with microscopic "
                f"findings: {int((d['n_findings'] > 0).sum()):,}; site linked to MeSH: {int(d['site_linked'].sum()):,}; "
                f"with images: {int(d['has_images'].sum()):,}", "",
                "### Lists", "", *head]
        rep += [row(lbl, metrics(d, name), ci=name == "final") for name, lbl in LABELS.items()]
        rep += ["", "Hit@10 of the final list with a Wilson 95% interval.", "", "### Final list by subgroup", "", *head]
        groups = [("All", d), ("Pathology-based diagnosis", d[d["pathology_based"]]),
                  ("Marker-named diagnosis", d[d["marker_named"]]), ("Not marker-named", d[~d["marker_named"]]),
                  ("With images", d[d["has_images"]]), ("Without images", d[~d["has_images"]]),
                  ("Gold in knowledge base", d[d["gold_in_kb"]]), ("Gold not in knowledge base", d[~d["gold_in_kb"]]),
                  ("Extractor named the gold (leak signal)", d[d["extractor_named_gold"]]),
                  ("Extractor did not name the gold", d[~d["extractor_named_gold"]])]
        rep += [row(f"{g} (n={len(x):,})", metrics(x, "final"), ci=True) for g, x in groups if len(x)]
        nn, ng = int(d["extractor_named"].sum()), int(d["extractor_named_gold"].sum())
        nv = int((d["extractor_named_gold"] & d["named_words_visible"]).sum())
        rep += ["", f"Leak signal: asked for a final diagnosis on the masked question, the step 5 extractor named one "
                f"in {nn:,} questions ({pct(nn, len(d))}); it names the gold in {ng:,} ({pct(ng, len(d))}), and in {nv:,} "
                f"of these all its words are in the visible text (a residual leak rather than an inference from the "
                f"evidence; see leak_signal_{s}.csv).", ""]
        top10 = fz[(fz["rank"] <= 10) & fz["case_id"].isin(set(d["case_id"]))]
        rules = top10["rule"].replace("", "other").value_counts()
        rep += ["Which rule decided the level, first 10 of the final list: "
                + ", ".join(f"{k} {v:,}" for k, v in rules.items())
                + f". Check the scorer with review_matcher_{splits[0]}.csv (blind; the answers are in the _key file).", ""]
        rep += ["### Fusion without one retriever", "", *head]
        rep += [row(f"without {r}", metrics(d, f"without_{r}")) for r in RETRIEVERS]
        rep += [row("all four (final)", metrics(d, "final")), ""]
        # examples
        ex = d.sample(min(args.examples, len(d)), random_state=args.seed)
        golds = {r["case_id"]: r["gold"]["final_diagnosis"] for r in recs}
        rep += ["### Examples (final list, first 5)", ""]
        for qid in ex["case_id"]:
            top = fz[(fz["case_id"] == qid) & (fz["rank"] <= 5)]
            rep.append(f"- **{qid}** gold: {golds[qid]}")
            for t in top.itertuples(index=False):
                via = ", ".join(f"{r} {getattr(t, f'rank_{r}')}" for r in RETRIEVERS
                                if pd.notna(getattr(t, f"rank_{r}")))
                mark = {2: "HIT", 1: "related", 0: ""}[int(t.level)]
                rep.append(f"  {t.rank}. {str(t.diagnosis)[:90]} ({t.kb_case_id}; {via}; markers +{t.n_agree}/-{t.n_contra})"
                           + (f" **{mark}**" if mark else ""))
        rep.append("")

    meta = {"splits": splits, "kb_cases": kb.n, "top_k": args.top_k, "rrf_k": args.rrf_k, "weights": weights,
            "demote": demote, "cap": args.cap, "image_model": args.image_model, "text_model": args.text_model,
            "include_undiagnosed": args.include_undiagnosed, "mesh": vocab is not None, "dense_agg": args.dense_agg,
            "seconds": round(time.time() - t0)}
    (out / "retrieval_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "retrieval_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
