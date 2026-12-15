#!/usr/bin/env python3
"""Step 12: grade the answers with an LLM judge, and check the judge against the hand-filled sheets.

    python3.10 scripts/12_judge.py --benchmark-dir data/benchmark_v1 \
        --answers 14b=data/interim/11_answers/answers_dev.parquet \
        --answers 72b=data/interim/11_answers_72b/answers_dev.parquet \
        --validate data/interim/10_retrieval/review_matcher_dev_round1.csv \
        --validate data/interim/10_retrieval/review_matcher_dev_round2.csv \
        --key data/interim/10_retrieval/review_matcher_dev_round2_key.csv \
        --validate data/interim/11_answers/review_answers_dev_filled.csv \
        --key data/interim/11_answers/review_answers_dev_key.csv \
        --out-dir data/interim/12_judge --model Qwen/Qwen2.5-72B-Instruct-AWQ

Needs the vLLM server; best run with a larger model than the one that wrote the answers. The judge sees
what the reviewer saw (the gold and the answer with their MeSH headings, not the case) and the rubric
the reviewer was given (pathographrag/judge.py); identical pairs are asked once and cached.

Three scorers are compared: the rules (step 10 DiagnosisMatcher, the `level` in the answers), the judge,
and the two together (the higher of the two grades: the rules are rarely wrong when they say same, the
judge knows synonyms they miss). Against each filled sheet, and all of them together: agreement with the
person on same vs not (precision and recall of same), related or same vs other, and kappa on all
three grades. The rules are compared only on sheets given with their --key (the scorer that made the
sheet; give the key only when that scorer is the frozen one). Per answers file and condition: accuracy
under each scorer with Wilson intervals, paired McNemar tests, and, when an answer sheet with its key is
given, the accuracy the rules would have once corrected by that sheet (the share the person called same
at each automatic grade, applied to all answers).

Writes judged_<label>.parquet, validation.parquet, judge_report.md and judge_meta.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.answer import mcnemar  # noqa: E402
from pathographrag.judge import GRADES, JUDGE_SCHEMA, JUDGE_SYSTEM, grade_of, judge_prompt, pair_key  # noqa: E402
from pathographrag.retrieval import cohen_kappa, wilson  # noqa: E402

COND = {"none": "question only", "bm25": "text RAG", "fused": "PathoGraphRAG", "bm25_revise": "text RAG, second opinion",
        "fused_revise": "PathoGraphRAG, second opinion", "know": "textbook RAG",
        "know_revise": "textbook RAG, second opinion"}
COMPARE = [("fused", "none"), ("fused", "bm25"), ("bm25", "none"), ("fused_revise", "none"), ("fused_revise", "fused"),
           ("fused_revise", "bm25_revise"), ("bm25_revise", "none"),
           ("know", "none"), ("fused", "know"), ("know_revise", "none"), ("fused_revise", "know_revise")]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def agreement(human: pd.Series, auto: pd.Series) -> dict:
    ok = human.notna() & auto.notna()
    h, a = human[ok].astype(int), auto[ok].astype(int)
    n = len(h)
    hs, as_ = h == 2, a == 2
    tp = int((hs & as_).sum())
    return {"n": n, "same_agree": int((hs == as_).sum()), "precision": (tp, int(as_.sum())), "recall": (tp, int(hs.sum())),
            "rel_agree": int(((h >= 1) == (a >= 1)).sum()), "kappa": cohen_kappa(h, a) if n else float("nan")}


def agree_cells(m: dict) -> str:
    lo, hi = wilson(m["same_agree"], m["n"])
    return (f"{pct(m['same_agree'], m['n'])} ({100 * lo:.0f}-{100 * hi:.0f}) | {m['precision'][0]}/{m['precision'][1]} | "
            f"{m['recall'][0]}/{m['recall'][1]} | {pct(m['rel_agree'], m['n'])} | {m['kappa']:.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark-dir", required=True, type=Path)
    p.add_argument("--answers", action="append", default=[], help="label=answers_<split>.parquet (step 11; repeatable)")
    p.add_argument("--validate", action="append", default=[], type=Path, help="A filled review sheet (repeatable)")
    p.add_argument("--key", action="append", default=[], type=Path,
                   help="The _key file of a --validate sheet: given right after it, it pairs with that sheet")
    p.add_argument("--selection-dir", type=Path, default=None,
                   help="Step 1 output (pathology_articles.parquet): accuracy by publication year, a check for "
                        "answers the model may remember from training")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--mode", default=None, choices=["response_format", "structured_outputs", "guided_json", "plain"])
    args = p.parse_args()
    t0 = time.time()
    out = args.out_dir
    (out / "cache").mkdir(parents=True, exist_ok=True)

    # sheets and their keys, paired by position on the command line
    order = [a.split("=", 1)[0] for a in sys.argv[1:] if a.split("=", 1)[0] in ("--validate", "--key")]
    keys, vi, ki = {}, -1, 0
    for a in order:
        if a == "--validate":
            vi += 1
        else:
            if vi < 0:
                raise SystemExit("--key must follow its --validate sheet")
            keys[vi] = args.key[ki]
            ki += 1

    recs = {}
    for f in sorted(args.benchmark_dir.glob("benchmark_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["case_id"]] = r
    gold_mesh = {c: "; ".join(x.get("mesh_name") or "(not linked)" for x in r["gold"].get("concepts") or [])
                 for c, r in recs.items()}

    # -- what to judge -----------------------------------------------------------------------------------------
    answer_sets = {}
    for spec in args.answers:
        label, path = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        a = pd.read_parquet(path)
        a["prompt"] = [judge_prompt(recs[c]["gold"]["final_diagnosis"], gold_mesh.get(c), dx,
                                    m if "diagnosis_mesh" in a else "") if isinstance(dx, str) and dx.strip() else None
                       for c, dx, m in zip(a["case_id"], a["diagnosis"],
                                           a["diagnosis_mesh"] if "diagnosis_mesh" in a else [""] * len(a))]
        answer_sets[label] = a
    sheets = []
    for i, path in enumerate(args.validate):
        s = pd.read_csv(path, encoding="utf-8-sig")
        other, omesh = ("answer", "answer_mesh") if "answer" in s else ("retrieved_diagnosis", "retrieved_mesh")
        s["human_level"] = s["human"].astype(str).str.strip().str.lower().map(GRADES)
        if s["human_level"].isna().any():
            raise SystemExit(f"{path}: rows without a valid `human` (same, related or other)")
        blank = [""] * len(s)
        s["prompt"] = [judge_prompt(g, gm, a, am) for g, gm, a, am in
                       zip(s["gold_diagnosis"], s["gold_mesh"] if "gold_mesh" in s else blank, s[other],
                           s[omesh] if omesh in s else blank)]
        if i in keys:
            k = pd.read_csv(keys[i], encoding="utf-8-sig")
            s = s.merge(k[["review_id", "auto"]], on="review_id", how="left")
            s["rule_level"] = s["auto"].map(GRADES)
        s["sheet"] = path.name
        s["kind"] = "answers" if other == "answer" else "retrieved cases"
        sheets.append(s)

    prompts = {pair_key(x): x for a in answer_sets.values() for x in a["prompt"] if x} | \
              {pair_key(x): x for s in sheets for x in s["prompt"]}
    from pathographrag.llm import LLMClient, prompt_version, run_batch
    client = LLMClient(args.base_url, args.model, mode=args.mode)
    print(f"Judge: {args.model} at {args.base_url}; {len(prompts):,} distinct pairs")
    res = run_batch(client, list(prompts.items()), JUDGE_SYSTEM, JUDGE_SCHEMA, out / "cache" / "judge.jsonl",
                    max_tokens=200, concurrency=args.concurrency, label="pairs")

    def judged(x):
        return grade_of(res.get(pair_key(x))) if isinstance(x, str) and x else None

    def reason(x):
        return ((res.get(pair_key(x)) or {}).get("output") or {}).get("reason") if isinstance(x, str) and x else None

    # -- the judge against the person ------------------------------------------------------------------------------
    rep = [f"# Step 12 data card: LLM judge ({args.model})", ""]
    calib = None
    if sheets:
        v = pd.concat(sheets, ignore_index=True)
        v["judge_level"] = v["prompt"].map(judged)
        v["judge_reason"] = v["prompt"].map(reason)
        if "rule_level" not in v:
            v["rule_level"] = float("nan")
        v["hybrid_level"] = v[["rule_level", "judge_level"]].max(axis=1).where(v["rule_level"].notna())
        v.drop(columns=["prompt"]).to_parquet(out / "validation.parquet", index=False)
        rep += ["## Against the person (the filled sheets)", "",
                "Same vs not: agreement (95% CI), precision and recall of same; then related or same vs other, and "
                "kappa on the three grades. The judge never saw these pairs' grades.", "",
                "| Sheet | Scorer | n | Same vs not | Precision | Recall | Related+ vs other | Kappa |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        groups = [(s, v[v["sheet"] == s]) for s in v["sheet"].unique()]
        groups += [("all sheets", v)] + [(f"all {kd}", v[v["kind"] == kd]) for kd in v["kind"].unique()]
        for name, g in groups:
            for scorer in ("rule", "judge", "hybrid"):
                col = g[f"{scorer}_level"]
                if col.notna().any():
                    m = agreement(g["human_level"], col)
                    rep.append(f"| {name} | {scorer} | {m['n']} | {agree_cells(m)} |")
        dis = v[v["judge_level"].notna() & (v["judge_level"] != v["human_level"])]
        names = {0: "other", 1: "related", 2: "same"}
        rep += ["", f"Judge disagreements with the person: {len(dis)} of {int(v['judge_level'].notna().sum())}", "",
                "| Sheet | Gold | Diagnosis | Person | Judge | Judge's reason |", "| --- | --- | --- | --- | --- | --- |"]
        for r in dis.itertuples(index=False):
            other = r.answer if isinstance(getattr(r, "answer", None), str) else getattr(r, "retrieved_diagnosis", "")
            rep.append(f"| {r.sheet[:22]} | {str(r.gold_diagnosis)[:60]} | {str(other)[:60]} | {names[int(r.human_level)]} | "
                       f"{names[int(r.judge_level)]} | {str(r.judge_reason)[:90]} |")
        ans = v[(v["kind"] == "answers") & v["rule_level"].notna()]
        if len(ans):                                   # P(person says same | rule grade), from the answer sheet
            calib = ans.groupby("rule_level")["human_level"].apply(lambda s: float((s == 2).mean())).to_dict()
        rep.append("")

    year_of = {}
    if args.selection_dir is not None:
        arts = pd.read_parquet(args.selection_dir / "pathology_articles.parquet", columns=["pmcid", "year"])
        by_pmc = dict(zip(arts["pmcid"].astype(str), pd.to_numeric(arts["year"], errors="coerce")))
        year_of = {c: by_pmc.get(str(r.get("pmcid"))) for c, r in recs.items()}

    # -- accuracy under each scorer ------------------------------------------------------------------------------
    for label, a in answer_sets.items():
        a["judge_level"] = a["prompt"].map(judged)
        a["rule_level"] = a["level"]
        a["hybrid_level"] = a[["rule_level", "judge_level"]].max(axis=1)
        a.drop(columns=["prompt"]).to_parquet(out / f"judged_{label}.parquet", index=False)
        conds = [c for c in COND if c in set(a["condition"])]
        n_q = a["case_id"].nunique()
        rep += [f"## Answers: {label} ({n_q:,} questions)", "",
                "| Condition | Rules | Judge | Rules + judge | Judge failed |"
                + (" Rules corrected by the answer sheet |" if calib else ""),
                "| --- | ---: | ---: | ---: | ---: |" + (" ---: |" if calib else "")]
        for c in conds:
            d = a[a["condition"] == c]
            cells = []
            for col in ("rule_level", "judge_level", "hybrid_level"):
                k = int((d[col] == 2).sum())
                lo, hi = wilson(k, len(d))
                cells.append(f"{pct(k, len(d))} ({100 * lo:.0f}-{100 * hi:.0f})")
            row = f"| {COND.get(c, c)} | " + " | ".join(cells) + f" | {int(d['judge_level'].isna().sum())} |"
            if calib:
                est = sum(calib.get(lv, 0.0) * float((d["rule_level"] == lv).mean()) for lv in (0, 1, 2))
                row += f" {100 * est:.1f}% |"
            rep.append(row)
        pairs = [(x, y) for x, y in COMPARE if x in conds and y in conds]
        if pairs:
            rep += ["", "| Comparison | Scorer | Difference | Right only in the first | Right only in the second | p |",
                    "| --- | --- | ---: | ---: | ---: | ---: |"]
            for x, y in pairs:
                for col, nm in (("rule_level", "rules"), ("judge_level", "judge"), ("hybrid_level", "rules + judge")):
                    piv = a.pivot(index="case_id", columns="condition", values=col).fillna(0) == 2
                    b1, b2, pv = mcnemar(piv[x].tolist(), piv[y].tolist())
                    rep.append(f"| {COND[x]} vs {COND[y]} | {nm} | {100 * (piv[x].mean() - piv[y].mean()):+.1f} points | "
                               f"{b1} | {b2} | {pv:.3g} |")
        if year_of:
            yr = a["case_id"].map(year_of)
            if yr.notna().any():
                qs = sorted(set(pd.Series(yr.dropna().unique()).quantile([0.25, 0.5, 0.75]).round().astype(int)))
                edges = [-1e9] + qs + [1e9]
                band = pd.cut(yr, edges, right=True, labels=[
                    f"to {qs[0]}" if i == 0 else (f"after {qs[-1]}" if i == len(qs) else f"{qs[i - 1] + 1}-{qs[i]}")
                    for i in range(len(qs) + 1)]) if qs else pd.Series("all", index=a.index)
                a["year_band"] = band.astype(str)
                rep += ["", "Correct (rules + judge) by publication year: the question alone doing much better on older "
                        "articles would suggest answers remembered from training.", "",
                        "| Years | Questions | " + " | ".join(COND[c] for c in conds) + " |",
                        "| --- | ---: |" + " ---: |" * len(conds)]
                for b in (list(band.cat.categories) if hasattr(band, "cat") else ["all"]):
                    sub = a[a["year_band"] == b]
                    nq = sub["case_id"].nunique()
                    if not nq:
                        continue
                    cells = [pct(int((sub[sub["condition"] == c]["hybrid_level"] == 2).sum()), nq) for c in conds]
                    rep.append(f"| {b} | {nq} | " + " | ".join(cells) + " |")
        rep.append("")
    meta = {"model": args.model, "pairs": len(prompts), "answers": list(answer_sets), "sheets": [str(x) for x in args.validate],
            "prompt_version": prompt_version(args.model, JUDGE_SYSTEM, JUDGE_SCHEMA), "calibration": calib,
            "seconds": round(time.time() - t0)}
    (out / "judge_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "judge_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
