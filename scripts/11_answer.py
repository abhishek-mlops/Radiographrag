#!/usr/bin/env python3
"""Step 11: answer each benchmark question with a cited diagnosis, with and without retrieval, and score it.

    python3.10 scripts/11_answer.py --benchmark-dir data/benchmark_v1 \
        --retrieval-dir data/interim/10_retrieval --queries-dir data/interim/10_queries \
        --graph-dir data/interim/07_graph \
        --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
        --mesh-cache data/interim/07_graph/mesh_cache \
        --out-dir data/interim/11_answers --split dev --limit 100      # pilot; then without --limit

Needs the vLLM server. Three conditions (pathographrag/answer.py): none (the question alone), bm25 (past
cases from text BM25: a conventional RAG) and fused (PathoGraphRAG's fused retrieval), each with the top
--evidence-k cases from step 10b. The same model, prompt and settings in every condition; only the
evidence differs. Answers are cached by question, condition and prompt, so a rerun is free and a
changed evidence pack is asked again.

Scoring: the answer's diagnosis is linked to MeSH with the step 7 linker and compared with the gold by
the step 10 DiagnosisMatcher (same / related / other; audited by hand, see README). Top-3 counts the
differential too. Reported per condition, with Wilson intervals, paired McNemar tests between
conditions, subgroups (pathology-based, marker-named, gold in the knowledge base, gold among the past
cases shown, leak signal), how often the answer follows a past case and whether that helps or misleads,
and the citation check (every quoted point found in its numbered source).

The knowledge baseline (step 13): know shows textbook passages from step 13's knowledge_<split>.parquet
(--knowledge-dir) instead of past cases, and know_revise shows them as a second opinion; same task, schema
and settings, with the system prompt and evidence header naming passages instead of cases. For these, "gold
shown" means a passage mentions every content word of the gold diagnosis, and following a past case does
not apply. The prompts of the other conditions are unchanged, so their cached answers stand.

Writes answers_<split>.parquet (one row per question and condition), answer_report.md,
answer_meta.json, and the raw answers in <out-dir>/cache.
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

from pathographrag.answer import (  # noqa: E402
    ALL_CONDITIONS, ANSWER_SCHEMA, ANSWER_SYSTEM, CONDITIONS, KNOW_SYSTEM, EvidenceBuilder, base_condition, build_prompt,
    clean_diagnosis, diagnosis_summary, is_knowledge, mcnemar, passage_line, prompt_key, question_sources, system_for,
    verify_citations,
)
from pathographrag.diagnosis import tokens  # noqa: E402
from pathographrag.graph import consolidate_markers, read_graph  # noqa: E402
from pathographrag.retrieval import DiagnosisMatcher, KnowledgeBase, dx_tokens, query_document, wilson  # noqa: E402

LABEL = {"none": "question only", "bm25": "text RAG (BM25 cases)", "fused": "PathoGraphRAG (fused cases)",
         "bm25_revise": "text RAG, second opinion", "fused_revise": "PathoGraphRAG, second opinion",
         "know": "textbook RAG (passages)", "know_revise": "textbook RAG, second opinion"}
COMPARE = [("fused", "none"), ("fused", "bm25"), ("bm25", "none"), ("fused_revise", "none"), ("fused_revise", "fused"),
           ("fused_revise", "bm25_revise"), ("bm25_revise", "none"),
           ("know", "none"), ("fused", "know"), ("know_revise", "none"), ("fused_revise", "know_revise")]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark-dir", required=True, type=Path)
    p.add_argument("--retrieval-dir", required=True, type=Path, help="Step 10b output (fused_/runs_/eval_<split>)")
    p.add_argument("--queries-dir", type=Path, default=None, help="Step 10a output (question markers; optional)")
    p.add_argument("--knowledge-dir", type=Path, default=None,
                   help="Step 13 output (knowledge_<split>.parquet), for the know and know_revise conditions")
    p.add_argument("--passage-chars", type=int, default=1000, help="Longest textbook passage shown (know conditions)")
    p.add_argument("--graph-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--split", default="dev")
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help=f"Comma-separated, from {', '.join(ALL_CONDITIONS)} (default: the five case conditions)")
    p.add_argument("--evidence-k", type=int, default=10, help="Past cases shown in the retrieval conditions")
    p.add_argument("--evidence-format", default="structured", choices=["structured", "plain"],
                   help="structured: each past case's markers as in / opposite to this patient, and a line grouping "
                        "the past cases by diagnosis; plain: the past cases only (the first pilot's format)")
    p.add_argument("--max-question-chars", type=int, default=30000)
    p.add_argument("--review-n", type=int, default=60, help="Answers in the blind scoring sheet (0 = none)")
    p.add_argument("--review-exclude", action="append", default=[], type=Path,
                   help="An answer sheet reviewed before: its questions are not drawn again (repeatable)")
    p.add_argument("--keep-errors", action="store_true",
                   help="Do not ask again answers that failed in an earlier run (keeps a reported run exactly as it was)")
    p.add_argument("--max-tokens", type=int, default=1000)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--mode", default=None, choices=["response_format", "structured_outputs", "guided_json", "plain"])
    p.add_argument("--mesh-desc", type=Path, default=None)
    p.add_argument("--mesh-supp", type=Path, default=None)
    p.add_argument("--mesh-cache", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None, help="Pilot: a fixed random subset of this many questions")
    p.add_argument("--examples", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    t0 = time.time()
    out = args.out_dir
    (out / "cache").mkdir(parents=True, exist_ok=True)
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    bad = [c for c in conds if c not in ALL_CONDITIONS]
    if bad:
        raise SystemExit(f"unknown condition(s) {bad}; choose from {', '.join(ALL_CONDITIONS)}")
    if any(is_knowledge(c) for c in conds) and args.knowledge_dir is None:
        raise SystemExit("the know conditions need --knowledge-dir (step 13 output)")
    if any(c.endswith("_revise") for c in conds) and "none" not in conds:
        raise SystemExit("a second opinion (*_revise) needs the question-only answers: add none to --conditions")
    conds = [c for c in conds if not c.endswith("_revise")] + [c for c in conds if c.endswith("_revise")]

    # -- inputs ---------------------------------------------------------------------------------------------
    recs = [json.loads(x) for x in (args.benchmark_dir / f"benchmark_{args.split}.jsonl").read_text(encoding="utf-8")
            .splitlines() if x.strip()]
    if args.limit:
        recs = sorted(recs, key=lambda r: hashlib.md5(f"{args.seed}{r['case_id']}".encode()).hexdigest())[:args.limit]
        recs = sorted(recs, key=lambda r: r["case_id"])
    rd = args.retrieval_dir
    fused = pd.read_parquet(rd / f"fused_{args.split}.parquet")
    runs = pd.read_parquet(rd / f"runs_{args.split}.parquet", columns=["case_id", "list", "rank", "kb_case_id", "level"])
    ev = pd.read_parquet(rd / f"eval_{args.split}.parquet").set_index("case_id")
    k = args.evidence_k
    lists = {"fused": {c: g.sort_values("rank")["kb_case_id"].tolist()[:k] for c, g in fused.groupby("case_id")},
             "bm25": {c: g.sort_values("rank")["kb_case_id"].tolist()[:k]
                      for c, g in runs[runs["list"] == "bm25"].groupby("case_id")}}
    passages = {}
    if any(is_knowledge(c) for c in conds):
        kn = pd.read_parquet(args.knowledge_dir / f"knowledge_{args.split}.parquet")
        lists["know"] = {c: g.sort_values("rank")["snippet_id"].tolist()[:k] for c, g in kn.groupby("case_id")}
        passages = {s: (t, x) for s, t, x in zip(kn["snippet_id"], kn["title"], kn["content"])}
    qmark = {}
    if args.queries_dir is not None:
        qm = pd.concat([pd.read_parquet(args.queries_dir / "query_markers.parquet"),
                        pd.read_parquet(args.queries_dir / "query_image_markers.parquet")], ignore_index=True)
        if len(qm):
            c = consolidate_markers(qm.assign(source=qm.get("source", "x")))
            qmark = {cid: dict(zip(g["marker"], g["result"])) for cid, g in c.groupby("case_id")}
    print("Reading the graph ...")
    graph = read_graph(args.graph_dir)
    cm = pd.read_parquet(args.graph_dir / "case_marker_summary.parquet")
    graph["case_markers"] = cm
    kb = KnowledgeBase(graph)
    builder = EvidenceBuilder(graph, cm)
    vocab = dx_linker = organ_linker = None
    if args.mesh_desc:
        from pathographrag.mesh import MeshVocab, make_linkers
        print("Reading MeSH and building the linkers ...")
        vocab = MeshVocab.from_files(args.mesh_desc, args.mesh_supp, cache_dir=args.mesh_cache or out / "mesh_cache")
        dx_linker, organ_linker = make_linkers(vocab)
    matcher = DiagnosisMatcher(kb, vocab, site_linker=organ_linker)

    # -- prompts ----------------------------------------------------------------------------------------------
    prompts = {}                                     # (condition, case) -> (key, prompt, sources, evidence, cut, ids)
    structured = args.evidence_format == "structured"
    qinfo = {}
    for r in recs:
        qinfo[r["case_id"]] = (*question_sources(r, args.max_question_chars), set(tokens(query_document(r))))

    def make(cond, r, first=None):
        cid = r["case_id"]
        sources, cut, qtok = qinfo[cid]
        base = base_condition(cond)
        ids = lists.get(base, {}).get(cid, []) if base != "none" else []
        if is_knowledge(cond):
            evidence = {f"E{i}": passage_line(*passages[s], args.passage_chars) for i, s in enumerate(ids, 1)}
            text = build_prompt(r, sources, evidence, cut, None, args.evidence_format, first, knowledge=True)
        else:
            evidence = {f"E{i}": builder.describe(c, qmark.get(cid, {}), qtok, compare=structured)
                        for i, c in enumerate(ids, 1)}
            summary = diagnosis_summary(ids, kb.dx_key, kb.text) if structured else None
            text = build_prompt(r, sources, evidence, cut, summary, args.evidence_format, first)
        prompts[(cond, cid)] = (prompt_key(cid, cond, text), text, sources, evidence, cut, ids)

    from pathographrag.llm import LLMClient, prompt_version, run_batch
    client = LLMClient(args.base_url, args.model, mode=args.mode)
    print(f"Server: {args.base_url}, model {args.model}, context {client.context_length() or 'unknown'} tokens")
    results = {}
    for cond in conds:
        for r in recs:
            first = None
            if cond.endswith("_revise"):                 # the model's own answer to the question alone
                o = (results["none"].get(prompts[("none", r["case_id"])][0]) or {}).get("output") or {}
                first = (clean_diagnosis(o.get("diagnosis")),
                         [clean_diagnosis(x) for x in (o.get("differential") or []) if clean_diagnosis(x)][:3])
            make(cond, r, first)
        items = [(v[0], v[1]) for (c, _), v in prompts.items() if c == cond]
        results[cond] = run_batch(client, items, system_for(cond), ANSWER_SCHEMA, out / "cache" / f"answers_{cond}.jsonl",
                                  max_tokens=args.max_tokens, concurrency=args.concurrency, label=cond,
                                  retry_errors=not args.keep_errors)

    # -- scoring -----------------------------------------------------------------------------------------------
    from pathographrag.mesh import link_diagnosis

    def links(text):
        if dx_linker is None or not text:
            return []
        return [(h["ui"], h["method"], float(i)) for i, (_, h) in enumerate(link_diagnosis(dx_linker, text, {})) if h]

    rows = []
    for r in recs:
        cid = r["case_id"]
        gold = matcher.gold(r)
        first_pg = None
        if "none" in conds:
            o = (results["none"].get(prompts[("none", cid)][0]) or {}).get("output") or {}
            fdx = clean_diagnosis(o.get("diagnosis"))
            first_pg = matcher.gold({"gold": {"final_diagnosis": fdx, "concepts": [
                {"mesh_ui": u, "method": m} for u, m, _ in links(fdx)]}}) if fdx else None
        e = ev.loc[cid] if cid in ev.index else {}
        for cond in conds:
            key, text, sources, evidence, cut, ids = prompts[(cond, cid)]
            rec = results[cond].get(key) or {}
            ans = rec.get("output") or {}
            dx = clean_diagnosis(ans.get("diagnosis"))
            diffs = [clean_diagnosis(x) for x in (ans.get("differential") or []) if clean_diagnosis(x)][:3]
            dl = links(dx)
            lv, rule = matcher.explain_text(gold, dx, dl)
            dl_names = "; ".join(vocab.name.get(u, u) for u, _, _ in dl) if vocab is not None else ""
            top3 = max([lv] + [matcher.explain_text(gold, x, links(x))[0] for x in diffs])
            chk = verify_citations(ans, sources, evidence)
            pg = matcher.gold({"gold": {"final_diagnosis": dx, "concepts": [{"mesh_ui": u, "method": m} for u, m, _ in dl]}}) \
                if dx else None
            if is_knowledge(cond):                       # passages: "shown" = mentions the gold; nothing to follow
                gt = dx_tokens(r["gold"]["final_diagnosis"])
                follows = []
                gold_shown = [f"E{i}" for i, s in enumerate(ids, 1) if gt and gt <= dx_tokens(" ".join(passages[s]))]
            else:
                follows = [f"E{i}" for i, c in enumerate(ids, 1) if pg is not None and matcher.same(pg, c)]
                gold_shown = [f"E{i}" for i, c in enumerate(ids, 1) if matcher.same(gold, c)]
            kept = bool(dx) and first_pg is not None and matcher.explain_text(first_pg, dx, dl, deep=False)[0] == 2
            rows.append({
                "case_id": cid, "condition": cond, "error": rec.get("error") if rec else "not run",
                "diagnosis": dx, "diagnosis_mesh": dl_names, "differential": diffs, "confidence": ans.get("confidence"),
                "level": lv, "rule": rule, "correct": lv == 2, "top3_correct": top3 == 2, "related_or_better": lv >= 1,
                "n_evidence": len(ids), "gold_shown": bool(gold_shown), "gold_shown_at": gold_shown[:1][0] if gold_shown else None,
                "follows_case": bool(follows), "follows": follows, "past_cases_used": chk["past_cases_used"],
                "same_as_question_only": kept,
                "n_citations": chk["n_citations"], "n_supported": chk["n_supported"],
                "n_missing_source": chk["n_missing_source"], "all_supported": chk["all_supported"],
                "cites_question": chk["cites_question"], "question_cut": cut,
                "pathology_based": bool(r["gold"].get("pathology_based")), "marker_named": bool(r["gold"].get("marker_named")),
                "gold_in_kb": bool(e.get("gold_in_kb", False)) if len(e) else False,
                "leak_signal": bool(e.get("extractor_named_gold", False)) if len(e) else False,
                "gold": r["gold"]["final_diagnosis"]})
    df = pd.DataFrame(rows)
    df.to_parquet(out / f"answers_{args.split}.parquet", index=False)

    # -- a blind sheet to check the scoring of answers by hand ---------------------------------------------------
    if args.review_n:
        seen = set()
        for f in args.review_exclude:
            seen |= set(pd.read_csv(f, encoding="utf-8-sig")["question_id"])
        cand = df[df["diagnosis"].str.len().gt(0) & ~df["case_id"].isin(seen)].sample(frac=1, random_state=args.seed)
        gm = {r["case_id"]: "; ".join(c["mesh_name"] or "(not linked)" for c in r["gold"].get("concepts") or [])
              for r in recs}
        per, chosen, used = max(args.review_n // 3, 1), [], set()
        for lv in (2, 1, 0):                              # a third per automatic level, one answer per question
            got = 0
            for i, q_ in zip(cand.index[cand["level"] == lv], cand.loc[cand["level"] == lv, "case_id"]):
                if got >= per:
                    break
                if q_ not in used:
                    chosen.append(i)
                    used.add(q_)
                    got += 1
        pick = df.loc[chosen].sample(frac=1, random_state=args.seed).reset_index(drop=True)
        sheet = pd.DataFrame({"review_id": [f"A{i + 1:03d}" for i in range(len(pick))], "question_id": pick["case_id"],
                              "gold_diagnosis": pick["gold"], "gold_mesh": pick["case_id"].map(gm),
                              "answer": pick["diagnosis"], "answer_mesh": pick["diagnosis_mesh"].replace("", "(not linked)"),
                              "human": "", "notes": ""})
        sheet.to_csv(out / f"review_answers_{args.split}.csv", index=False, encoding="utf-8-sig")
        pick[["condition", "level", "rule"]].assign(review_id=sheet["review_id"], auto=pick["level"].map(
            {2: "same", 1: "related", 0: "other"})) [["review_id", "condition", "auto", "rule"]] \
            .to_csv(out / f"review_answers_{args.split}_key.csv", index=False, encoding="utf-8-sig")

    # -- report ------------------------------------------------------------------------------------------------
    n_q = len(recs)
    rep = [f"# Step 11 data card: answers ({args.split}, {n_q:,} questions" + (", pilot subset" if args.limit else "")
           + f"; {args.model})", "",
           f"Conditions: {', '.join(f'{c} = {LABEL[c]}' for c in conds)}; {k} past cases per retrieval condition "
           f"({args.evidence_format} evidence). "
           "Scored by the step 10 DiagnosisMatcher (same = correct; related; other), the answer linked to MeSH"
           + (" with the step 7 linker." if dx_linker is not None else " (no MeSH given: words only)."), "",
           "## Accuracy", "",
           "| Condition | Answered | Correct | 95% CI | Correct in top 3 | Related or better | All citations found | Cites the question |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cond in conds:
        d = df[df["condition"] == cond]
        ok = int(d["correct"].sum())
        lo, hi = wilson(ok, len(d))
        rep.append(f"| {LABEL[cond]} | {pct(int(d['error'].isna().sum()), len(d))} | {pct(ok, len(d))} | "
                   f"{100 * lo:.0f}-{100 * hi:.0f}% | {pct(int(d['top3_correct'].sum()), len(d))} | "
                   f"{pct(int(d['related_or_better'].sum()), len(d))} | {pct(int(d['all_supported'].sum()), len(d))} | "
                   f"{pct(int(d['cites_question'].sum()), len(d))} |")
    piv = df.pivot(index="case_id", columns="condition", values="correct")
    pairs = [(a, b) for a, b in COMPARE if a in conds and b in conds]
    if pairs:
        rep += ["", "## Paired comparisons (same questions; exact McNemar test)", "",
                "| Comparison | Difference | Right only in the first | Right only in the second | p |",
                "| --- | ---: | ---: | ---: | ---: |"]
        for a, b in pairs:
            x, y, pv = mcnemar(piv[a].tolist(), piv[b].tolist())
            rep.append(f"| {LABEL[a]} vs {LABEL[b]} | {100 * (piv[a].mean() - piv[b].mean()):+.1f} points | {x} | {y} | "
                       f"{pv:.3g} |")
    groups = [("All", lambda d: d.index == d.index), ("Pathology-based", lambda d: d["pathology_based"]),
              ("Marker-named diagnosis", lambda d: d["marker_named"]),
              ("Gold in knowledge base", lambda d: d["gold_in_kb"]), ("Gold not in knowledge base", lambda d: ~d["gold_in_kb"]),
              ("No leak signal", lambda d: ~d["leak_signal"])]
    rep += ["", "## Correct by subgroup", "", "| Subgroup | n | " + " | ".join(LABEL[c] for c in conds) + " |",
            "| --- | ---: |" + " ---: |" * len(conds)]
    base = df[df["condition"] == conds[0]].set_index("case_id")
    for name, f in groups:
        ids_ = set(base.index[f(base)])
        if not ids_:
            continue
        cells = [pct(int(df[(df["condition"] == c) & df["case_id"].isin(ids_)]["correct"].sum()), len(ids_)) for c in conds]
        rep.append(f"| {name} | {len(ids_):,} | " + " | ".join(cells) + " |")
    for cond in [c for c in conds if c != "none"]:
        d = df[df["condition"] == cond]
        shown, follow = d[d["gold_shown"]], d[d["follows_case"]]
        if is_knowledge(cond):
            rep += ["", f"## How the {LABEL[cond]} answers use the passages", "",
                    f"- A passage among the {k} shown mentions every content word of the gold diagnosis: {len(shown):,} "
                    f"({pct(len(shown), len(d))}); answered correctly then: {pct(int(shown['correct'].sum()), len(shown))}; "
                    f"otherwise: {pct(int(d[~d['gold_shown']]['correct'].sum()), int((~d['gold_shown']).sum()))}"]
        else:
            rep += ["", f"## How the {LABEL[cond]} answers use the past cases", "",
                    f"- Gold diagnosis among the {k} past cases shown: {len(shown):,} ({pct(len(shown), len(d))}); answered "
                    f"correctly then: {pct(int(shown['correct'].sum()), len(shown))}; when not shown: "
                    f"{pct(int(d[~d['gold_shown']]['correct'].sum()), int((~d['gold_shown']).sum()))}",
                    f"- The answer is the diagnosis of a past case shown: {len(follow):,} ({pct(len(follow), len(d))}); "
                    f"correct {int(follow['correct'].sum()):,}, wrong {int((~follow['correct']).sum()):,} (misled)",
                    f"- Gold shown but answered wrong (evidence not used): {int((d['gold_shown'] & ~d['correct']).sum()):,}"]
        if "none" in conds:
            nn = df[df["condition"] == "none"].set_index("case_id")["correct"]
            dd = d.set_index("case_id")
            right = nn.reindex(dd.index).fillna(False).astype(bool)
            gain = dd[dd["correct"] & ~right]
            loss = dd[~dd["correct"] & right]
            rep.append(f"- Against the question alone: {len(gain):,} questions gained ({int(gain['gold_shown'].sum()):,} with "
                       f"the gold shown), {len(loss):,} lost" + ("" if is_knowledge(cond) else
                       f" ({int(loss['follows_case'].sum()):,} by following a past case)"))
    revise = [c for c in conds if c.endswith("_revise")]
    if revise:
        nn = df[df["condition"] == "none"].set_index("case_id")["correct"]
        rep += ["", "## Second opinion: did the answer change?", "",
                "| Condition | Kept the first reading | Changed | wrong to right | right to wrong | wrong to wrong |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for cond in revise:
            d = df[df["condition"] == cond].set_index("case_id")
            first_ok = nn.reindex(d.index).fillna(False).astype(bool)
            ch = ~d["same_as_question_only"]
            rep.append(f"| {LABEL[cond]} | {pct(int((~ch).sum()), len(d))} | {pct(int(ch.sum()), len(d))} | "
                       f"{int((ch & ~first_ok & d['correct']).sum())} | {int((ch & first_ok & ~d['correct']).sum())} | "
                       f"{int((ch & ~first_ok & ~d['correct']).sum())} |")
    rep += ["", "## Citations", ""]
    for cond in conds:
        d = df[df["condition"] == cond]
        nc, ns, nm = int(d["n_citations"].sum()), int(d["n_supported"].sum()), int(d["n_missing_source"].sum())
        rep.append(f"- {LABEL[cond]}: {nc:,} quoted points, found in their source {pct(ns, nc)}, source not in the "
                   f"prompt {nm:,}; answers citing nothing: {int((d['n_citations'] == 0).sum()):,}")
    errs = df[df["error"].notna()]
    if len(errs):
        rep += ["", f"Errors: {len(errs):,} (" + ", ".join(f"{c} {n}" for c, n in errs["condition"].value_counts().items())
                + "), e.g. " + str(errs["error"].iat[0])[:200]]
    rep += ["", "## Examples", ""]
    rng = np.random.default_rng(args.seed)
    for cid in rng.choice(sorted(df["case_id"].unique()), size=min(args.examples, n_q), replace=False):
        d = df[df["case_id"] == cid].set_index("condition")
        rep.append(f"- **{cid}** gold: {d['gold'].iat[0]}")
        for cond in conds:
            x = d.loc[cond]
            mark = {2: "**correct**", 1: "related", 0: "wrong"}[int(x["level"])]
            rep.append(f"  - {cond}: {x['diagnosis'] or '(no answer)'} ({mark}" + (f"; follows {', '.join(x['follows'])}"
                       if len(x["follows"]) else "") + (f"; gold shown at {x['gold_shown_at']}" if isinstance(x["gold_shown_at"], str) else "") + ")")
    rep.append("")
    meta = {"split": args.split, "questions": n_q, "limit": args.limit, "conditions": conds, "evidence_k": k,
            "evidence_format": args.evidence_format,
            "model": args.model, "max_question_chars": args.max_question_chars, "mesh": vocab is not None,
            "prompt_version": prompt_version(args.model, ANSWER_SYSTEM, ANSWER_SCHEMA), "seconds": round(time.time() - t0)}
    if any(is_knowledge(c) for c in conds):
        meta.update(knowledge_dir=str(args.knowledge_dir), passage_chars=args.passage_chars,
                    knowledge_prompt_version=prompt_version(args.model, KNOW_SYSTEM, ANSWER_SCHEMA))
    (out / "answer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "answer_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
