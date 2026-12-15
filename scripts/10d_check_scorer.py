#!/usr/bin/env python3
"""Step 10d: how well does the automatic scorer agree with a person? (CPU, seconds)

    python3.10 scripts/10d_check_scorer.py --benchmark-dir data/benchmark_v1 \
        --graph-dir data/interim/07_graph \
        --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
        --mesh-cache data/interim/07_graph/mesh_cache \
        --review review_matcher_dev_round1.csv --key review_matcher_dev_round1_key.csv \
        --out data/interim/10_retrieval/scorer_check_round1.md

Reads filled scorer sheets (step 10b's review_matcher_<split>.csv, or step 11's review_answers_<split>.csv,
with `human` set to same, related or other; an answer sheet is linked to MeSH again, so give --mesh-desc), scores every pair again with the current DiagnosisMatcher and reports agreement: the 3 x 3
table, raw agreement, Cohen's kappa (unweighted and linearly weighted), and the two cut-offs that matter
(same vs not: is a hit a hit? related or same vs other), with Wilson intervals, then every disagreement
with the rule that decided it. With --key (the sheet's answers as step 10b wrote them), the scorer that
made the sheet is reported beside the current one: on a sheet that shaped the rules this shows the
fixes; on a fresh sheet, the current scorer's line is the audit.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.graph import read_graph  # noqa: E402
from pathographrag.retrieval import LEVELS, DiagnosisMatcher, KnowledgeBase, cohen_kappa, wilson  # noqa: E402

NAMES = {v: k for k, v in LEVELS.items()}


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


def summary(human, auto) -> list[str]:
    n = len(human)
    agree = int((human == auto).sum())
    out = [f"- Agreement {agree}/{n} ({pct(agree, n)}); Cohen's kappa {cohen_kappa(human, auto):.2f} "
           f"(linearly weighted {cohen_kappa(human, auto, 'linear'):.2f})"]
    for label, cut in (("same vs not", 2), ("related or same vs other", 1)):
        h, a = human >= cut, auto >= cut
        tp, ok = int((h & a).sum()), int((h == a).sum())
        lo, hi = wilson(ok, n)
        out.append(f"- {label}: agreement {ok}/{n} ({pct(ok, n)}; 95% CI {100 * lo:.0f}-{100 * hi:.0f}%), "
                   f"precision {pct(tp, int(a.sum()))} ({tp}/{int(a.sum())}), recall {pct(tp, int(h.sum()))} "
                   f"({tp}/{int(h.sum())})")
    return out


def table(human, auto) -> list[str]:
    t = pd.crosstab(pd.Series(auto.map(NAMES), name="auto"), pd.Series(human.map(NAMES), name="human"))
    t = t.reindex(index=["same", "related", "other"], columns=["same", "related", "other"], fill_value=0)
    return (["| scorer \\ person | same | related | other |", "| --- | ---: | ---: | ---: |"]
            + [f"| {i} | " + " | ".join(str(int(v)) for v in r) + " |" for i, r in t.iterrows()])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark-dir", required=True, type=Path)
    p.add_argument("--graph-dir", required=True, type=Path)
    p.add_argument("--review", required=True, action="append", type=Path, help="Filled sheet (repeatable)")
    p.add_argument("--key", action="append", default=[], type=Path, help="Its _key file (optional, repeatable)")
    p.add_argument("--mesh-desc", type=Path, default=None)
    p.add_argument("--mesh-supp", type=Path, default=None)
    p.add_argument("--mesh-cache", type=Path, default=None)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    sheet = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in args.review], ignore_index=True)
    sheet["human"] = sheet["human"].astype(str).str.strip().str.lower()
    bad = sheet[~sheet["human"].isin(LEVELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have no valid `human` (same, related or other): "
                         + ", ".join(bad["review_id"].astype(str).head(10)))
    graph = read_graph(args.graph_dir)
    kb = KnowledgeBase(graph, include_undiagnosed=True)
    answers = "answer" in sheet.columns
    vocab = linker = dx_linker = None
    if args.mesh_desc:
        from pathographrag.mesh import MeshVocab, make_linkers
        vocab = MeshVocab.from_files(args.mesh_desc, args.mesh_supp, cache_dir=args.mesh_cache)
        dx_linker, linker = make_linkers(vocab)
    if answers and dx_linker is None:
        print("note: no --mesh-desc, so answers are compared by their words only")
    recs = {}
    for f in sorted(args.benchmark_dir.glob("benchmark_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["case_id"]] = r
    m = DiagnosisMatcher(kb, vocab, site_linker=linker)
    rows = []
    from pathographrag.mesh import link_diagnosis
    for r in sheet.itertuples(index=False):
        if r.question_id not in recs:
            raise SystemExit(f"{r.review_id}: question {r.question_id} not found")
        gold = m.gold(recs[r.question_id])
        if answers:
            text = "" if pd.isna(r.answer) else str(r.answer)
            links = [(h["ui"], h["method"], float(i)) for i, (_, h) in enumerate(link_diagnosis(dx_linker, text, {})) if h] \
                if dx_linker is not None and text else []
            lv, rule = m.explain_text(gold, text, links)
        else:
            if r.retrieved_case not in kb.index:
                raise SystemExit(f"{r.review_id}: case {r.retrieved_case} not found")
            lv, rule = m.explain(gold, r.retrieved_case)
        rows.append({"review_id": r.review_id, "now": lv, "now_rule": rule or "other"})
    d = sheet.merge(pd.DataFrame(rows), on="review_id")
    human = d["human"].map(LEVELS)
    rep = [f"# Scorer check ({len(d)} pairs from {', '.join(f.name for f in args.review)})", "",
           "## Current scorer", "", *summary(human, d["now"]), "", *table(human, d["now"]), ""]
    if args.key:
        key = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in args.key], ignore_index=True)
        d = d.merge(key.rename(columns={"auto": "then", "rule": "then_rule"}), on="review_id", how="left")
        then = d["then"].map(LEVELS)
        if then.notna().all():
            rep += ["## Scorer that made the sheet", "", *summary(human, then.astype(int)), "",
                    *table(human, then.astype(int)), ""]
    rules = [f"{rule} {int((g['human'].map(LEVELS) == g['now']).sum())}/{len(g)}" for rule, g in d.groupby("now_rule")]
    rep += ["Agreement by the rule that decided: " + ", ".join(rules), "", "## Disagreements (current scorer)", "",
            f"| id | gold | {'answer' if answers else 'retrieved'} | person | scorer (rule) | notes |",
            "| --- | --- | --- | --- | --- | --- |"]
    other = "answer" if answers else "retrieved_diagnosis"
    for r in d[human != d["now"]].itertuples(index=False):
        rep.append(f"| {r.review_id} | {str(r.gold_diagnosis)[:70]} | {str(getattr(r, other))[:70]} | {r.human} | "
                   f"{NAMES[r.now]} ({r.now_rule}) | {str(r.notes if isinstance(r.notes, str) else '')[:90]} |")
    rep.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
