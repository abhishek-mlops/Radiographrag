#!/usr/bin/env python3
"""Step 10c: choose the fusion weights on dev, with an honest estimate of what tuning gains.

    python3.10 scripts/10c_tune_fusion.py --retrieval-dir data/interim/10_retrieval --split dev

Seconds, CPU, no recomputation: re-fuses the lists step 10b stored (runs_<split>.parquet: each
retriever's top 100, every case already marked as carrying the gold diagnosis or not) for every
combination of RRF weights (graph, image, bm25 and one of the two dense lists) and RRF k, and scores
hit@10 (MRR@10 breaks ties).

Choosing the best of a thousand combinations on the same questions flatters it, so the gain is
estimated by cross-validation: the questions are split into --folds parts, the best combination on
the others is scored on each part in turn, and the result is compared with the default (all weights
1, k 60) on the same parts. Only if the cross-validated gain is real is the combination chosen on all
of dev worth using; the command line for step 10b is printed either way. Demotion and the diversity
cap are left out here (step 10b applies them; on dev they change hit@10 by tenths of a point).

Writes fusion_tuning.md and fusion_grid_<split>.csv in the retrieval folder.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.retrieval import fused_hits, rank_tensor, rrf_terms, wilson  # noqa: E402

BASE = ["graph", "image", "bm25"]
DENSE = ["dense", "dense_max"]


def pct(x):
    return f"{100 * x:.1f}%"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrieval-dir", required=True, type=Path, help="Step 10b output")
    p.add_argument("--split", default="dev")
    p.add_argument("--weights", default="0,0.5,1,1.5,2", help="Grid of weights per retriever")
    p.add_argument("--ks", default="10,30,60,100", help="Grid of RRF k")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    d = args.retrieval_dir
    runs = pd.read_parquet(d / f"runs_{args.split}.parquet")
    ev = pd.read_parquet(d / f"eval_{args.split}.parquet")
    qids = ev["case_id"].tolist()
    names = BASE + DENSE
    runs = runs[runs["list"].isin(names)]
    same = runs[runs["level"] == 2].groupby("case_id")["kb_case_id"].agg(set).to_dict()
    by_q = {q: {n: g.sort_values("rank")["kb_case_id"].tolist() for n, g in gq.groupby("list")}
            for q, gq in runs.groupby("case_id")}
    ranks, hits, _ = rank_tensor([by_q.get(q, {}) for q in qids], names, [same.get(q, set()) for q in qids])
    grid = [float(x) for x in args.weights.split(",")]
    ks = [int(x) for x in args.ks.split(",")]

    configs = []
    for ws in itertools.product(grid, repeat=len(BASE) + 1):
        for dense in DENSE:
            w = dict(zip(BASE, ws[:3])) | {"dense": 0.0, "dense_max": 0.0}
            w[dense] = ws[3]
            if not any(w.values()) or (ws[3] == 0 and dense == "dense_max"):
                continue                                    # no list, or the same as the "dense" variant
            for k in ks:
                configs.append((w, k, dense))
    print(f"{len(qids):,} questions, {len(configs):,} combinations ...")
    H = np.zeros((len(configs), len(qids)), bool)
    RR = np.zeros((len(configs), len(qids)), np.float32)
    inv = {k: rrf_terms(ranks, k) for k in ks}
    for i, (w, k, _) in enumerate(configs):
        H[i], RR[i] = fused_hits(ranks, hits, [w[n] for n in names], k, inv=inv[k])
    default = next(i for i, (w, k, dn) in enumerate(configs)
                   if k == 60 and dn == "dense" and all(w[n] == 1.0 for n in ["graph", "image", "bm25", "dense"]))

    def best(idx):
        """Highest hit@10 on these questions, then MRR@10, then the earliest (simplest) combination."""
        h, r = H[:, idx].mean(axis=1), RR[:, idx].mean(axis=1)
        return int(np.lexsort((np.arange(len(configs)), -r, -h))[0])

    rng = np.random.default_rng(args.seed)
    folds = np.array_split(rng.permutation(len(qids)), max(1, min(args.folds, len(qids))))
    cv_h, cv_r, df_h, df_r, chosen = [], [], [], [], []
    for f in folds:
        train = np.setdiff1d(np.arange(len(qids)), f)
        b = best(train if len(train) else f)
        chosen.append(b)
        cv_h += list(H[b, f])
        cv_r += list(RR[b, f])
        df_h += list(H[default, f])
        df_r += list(RR[default, f])
    cv_h, df_h = np.array(cv_h), np.array(df_h)
    diff = cv_h.astype(int) - df_h.astype(int)
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    final = best(np.arange(len(qids)))
    w, k, dn = configs[final]

    def desc(i):
        w_, k_, dn_ = configs[i]
        return ", ".join(f"{n} {w_[n]:g}" for n in names if w_[n]) + f"; k {k_}"

    table = pd.DataFrame([{**{f"w_{n}": c[0][n] for n in names}, "k": c[1], "hit10": H[i].mean(), "mrr10": RR[i].mean()}
                          for i, c in enumerate(configs)]).sort_values(["hit10", "mrr10"], ascending=False)
    table.to_csv(d / f"fusion_grid_{args.split}.csv", index=False)
    lo, hi = wilson(int(cv_h.sum()), len(cv_h))
    weights_arg = ",".join(f"{n}={w[n]:g}" for n in ["graph", "image", "bm25"]) + f",dense={w[dn]:g}"
    rep = [f"# Step 10c: fusion tuning ({args.split}, {len(qids):,} questions)", "",
           f"{len(configs):,} combinations of weights {args.weights} for graph, image, bm25 and one dense list "
           f"(mean or best question chunk), and k {args.ks}; scored on hit@10, MRR@10 breaking ties. Without "
           f"demotion and the diversity cap.", "",
           "| | Hit@10 | MRR@10 |", "| --- | ---: | ---: |",
           f"| Default (all 1, k 60), all questions | {pct(H[default].mean())} | {RR[default].mean():.3f} |",
           f"| Best on all questions (in-sample, optimistic) | {pct(H[final].mean())} | {RR[final].mean():.3f} |",
           f"| Default, {len(folds)}-fold | {pct(df_h.mean())} | {np.mean(df_r):.3f} |",
           f"| Tuned, {len(folds)}-fold (chosen without the part scored) | {pct(cv_h.mean())} ({100 * lo:.0f}-{100 * hi:.0f}) "
           f"| {np.mean(cv_r):.3f} |", "",
           f"Cross-validated gain over the default: {100 * diff.mean():+.1f} points of hit@10 "
           f"(standard error {100 * se:.1f}; paired over questions).",
           "The default reproduces step 10b's \"RRF of the four\" row when that run used the default settings.", "",
           "Chosen per fold: " + " | ".join(desc(b) for b in chosen), "",
           f"Chosen on all of {args.split}: **{desc(final)}**" + (f" (dense: {dn})" if w[dn] else ""), "",
           "Rerun step 10b with it (only if the cross-validated gain is clearly above zero):", "",
           "```", f"--weights {weights_arg} --rrf-k {k} --dense-agg {'max' if dn == 'dense_max' else 'mean'}", "```", "",
           "Ten best combinations on all questions:", "",
           "| " + " | ".join(names) + " | k | Hit@10 | MRR@10 |", "|" + " ---: |" * (len(names) + 3)]
    rep += ["| " + " | ".join(f"{r[f'w_{n}']:g}" for n in names) + f" | {int(r['k'])} | {pct(r['hit10'])} | {r['mrr10']:.3f} |"
            for _, r in table.head(10).iterrows()]
    rep.append("")
    (d / "fusion_tuning.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
