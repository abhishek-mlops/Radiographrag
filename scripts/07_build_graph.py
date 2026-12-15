#!/usr/bin/env python3
"""Step 7: assemble the case graph (graph split only) as node and edge tables.

    python3.10 scripts/07_build_graph.py --selection-dir data/interim/01_pathology \
        --text-dir data/interim/04_text --split-dir data/interim/02_split \
        --extract-dir data/interim/05_extract --encode-dir data/interim/06_encode \
        --alt-encode quiltnet=data/interim/06_encode_quiltnet \
        --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
        --out-dir data/interim/07_graph

Writes nodes/<Label>.parquet and edges/<TYPE>.parquet (see pathographrag/graph.py for the schema),
case_marker_summary.parquet (one consolidated result per case and marker) and graph_report.md:
node and edge counts, integrity checks (every image has a case and a stain, no image is both positive
and negative for a marker, no dev/test item in the graph), MeSH linking coverage with samples to check,
and the marker profiles of the most frequent diagnoses. The first run reads the MeSH XML (a few
minutes) and caches it as parquet in <out-dir>/mesh_cache.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.graph import build_graph, write_graph  # noqa: E402
from pathographrag.mesh import MeshVocab, make_linkers  # noqa: E402


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def table(df: pd.DataFrame, cols, n=15) -> list[str]:
    if not len(df):
        return ["(none)", ""]
    out = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
    for r in df.head(n).itertuples(index=False):
        out.append("| " + " | ".join(str(v).replace("|", "/")[:90] for v in r) + " |")
    return out + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("selection", "text", "split", "extract", "encode"):
        p.add_argument(f"--{a}-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--image-model", default="conch")
    p.add_argument("--text-model", default="medcpt")
    p.add_argument("--alt-encode", action="append", default=[],
                   help="Extra image embeddings to reference, as model=dir (e.g. quiltnet=data/interim/06_encode_quiltnet)")
    p.add_argument("--mesh-desc", type=Path, default=None, help="desc2026.gz (without it, diagnoses stay text)")
    p.add_argument("--mesh-supp", type=Path, default=None, help="supp2026.gz (rare-disease records; optional)")
    p.add_argument("--fuzzy-threshold", type=float, default=0.85)
    args = p.parse_args()
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    vocab = dx_linker = organ_linker = None
    if args.mesh_desc:
        print("Reading MeSH (cached after the first run) ...")
        vocab = MeshVocab.from_files(args.mesh_desc, args.mesh_supp, cache_dir=out / "mesh_cache")
        dx_linker, organ_linker = make_linkers(vocab, args.fuzzy_threshold)
        print(f"  {len(vocab.desc):,} descriptors, {len(vocab.supp):,} rare-disease records, "
              f"{len(dx_linker.terms):,} disease terms, {len(organ_linker.terms):,} anatomy terms")
    alt = dict(a.split("=", 1) for a in args.alt_encode)
    print("Building the graph ...")
    g = build_graph(args.selection_dir, args.text_dir, args.split_dir, args.extract_dir, args.encode_dir,
                    dx_linker=dx_linker, organ_linker=organ_linker, vocab=vocab, image_model=args.image_model,
                    text_model=args.text_model, alt_image_dirs=alt)
    write_graph(g, out)
    N, E = g["nodes"], g["edges"]

    rep = ["# Step 7 data card: case graph", "",
           f"Graph split only. Image embeddings: {args.image_model}" + (f" (also {', '.join(alt)})" if alt else "")
           + f"; text: {args.text_model}; vocabulary: " + ("MeSH" if vocab is not None else "none (diagnoses as text)")
           + ".", "", "## Nodes and edges", "", "| Node | Count |", "| --- | ---: |"]
    rep += [f"| {k} | {len(v):,} |" for k, v in N.items()]
    rep += ["", "| Edge | Count |", "| --- | ---: |"] + [f"| {k} | {len(v):,} |" for k, v in E.items()] + [""]

    img, case = N["Image"], N["Case"]
    stained = set(E["STAINED_WITH"]["src"])
    class_stained = set(E["STAINED_WITH"].loc[E["STAINED_WITH"]["source"].str.startswith("label"), "src"])
    micro = img[img["image_kind"] != "gross"]
    conflicts = g["stats"]["image_conflicts"]
    leak = g["stats"]["dev_test_leak"]
    rep += ["## Integrity", "",
            f"- Images with a case: {pct(int(img['case_id'].isin(set(case['case_id'])).sum()), len(img))}",
            f"- Images (excluding gross specimens) with a stain: {pct(len(stained & set(micro['file'])), len(micro))} "
            f"(from the MultiCaRe labels alone: {pct(len(class_stained & set(micro['file'])), len(micro))}; target 95%)",
            f"- Images with an embedding: {pct(int(((img['emb_row'] >= 0) & img['image_ok']).sum()), len(img))}; "
            f"captions with an embedding: {pct(int((img['caption_emb_row'] >= 0).sum()), int((img['caption'] != '').sum()))}; "
            f"chunks with an embedding: {pct(int((N['Chunk']['emb_row'] >= 0).sum()), len(N['Chunk']))}",
            f"- Images both positive and negative for the same marker: {conflicts['src'].nunique():,} "
            f"({len(conflicts):,} image-marker pairs; usually two cell populations in one caption, e.g. "
            f"'CD34 positive in vessels, negative in tumour cells')",
            f"- Cases with a marker reported both positive and negative (e.g. biopsy vs resection): "
            f"{g['case_markers'].loc[g['case_markers']['result'] == 'conflicting', 'case_id'].nunique():,}",
            f"- Dev or test items in the graph: {leak['cases']} cases, {leak['images']} images (must be 0)",
            f"- Veterinary cases kept with veterinary=true (excluded from retrieval by default): "
            f"{int(case['veterinary'].sum()):,}", ""]
    if len(conflicts):
        rep += ["Examples of image-level conflicts:", ""] + table(conflicts, ["Image", "Marker"], 8)

    dw = E["DIAGNOSED_WITH"]
    fin = dw[dw["role"] == "final"]
    n_dx = int(case["final_diagnosis"].notna().sum())
    if vocab is not None:
        cases_linked = fin[fin["link_method"] != "text"].groupby("src").size()
        m = fin.drop_duplicates("src")["link_method"].value_counts()
        rep += ["## Diagnosis linking (MeSH)", "",
                f"- Graph cases with a final diagnosis: {n_dx:,}; linked to MeSH: {len(cases_linked):,} "
                f"({pct(len(cases_linked), n_dx)})",
                "- First part by method: " + ", ".join(f"{k} {v:,}" for k, v in m.items()),
                f"- Diagnosis nodes: {len(N['Diagnosis']):,} (MeSH {int((N['Diagnosis']['source'] == 'mesh').sum()):,}, "
                f"ancestors added for IS_A {int((N['Diagnosis']['source'] == 'mesh_ancestor').sum()):,}, "
                f"text only {int((N['Diagnosis']['source'] == 'text').sum()):,})", "",
                "Most frequent final diagnoses not linked:", ""]
        un = fin[fin["link_method"] == "text"]["text"].str.lower().value_counts().reset_index()
        rep += table(un, ["Diagnosis text", "Cases"], 15)
        for method in ("fuzzy", "general"):
            s = fin[fin["link_method"] == method].drop_duplicates("text")
            s = s.assign(mesh=s["dst"].map(dict(zip(N["Diagnosis"]["diagnosis"], N["Diagnosis"]["name"]))))
            rep += [f"Sample of {method} links to check:", ""]
            rep += table(s.sample(min(15, len(s)), random_state=0)[["text", "mesh", "link_score"]],
                         ["Diagnosis text", "MeSH concept", "Score"], 15)
        li = E["LOCATED_IN"]
        n_site = int(case["primary_site"].notna().sum())
        rep += ["## Site linking (MeSH anatomy)", "",
                f"- Cases with a primary site: {n_site:,}; linked: {len(li):,} ({pct(len(li), n_site)}); by method: "
                + ", ".join(f"{k} {v:,}" for k, v in li["link_method"].value_counts().items()), "",
                "Most frequent sites not linked:", ""]
        linked = set(li["src"])
        uns = case[case["primary_site"].notna() & ~case["case_id"].isin(linked)]["primary_site"].str.lower()
        rep += table(uns.value_counts().reset_index(), ["Site", "Cases"], 12)

    prof = E["MARKER_PROFILE"]
    if len(prof):
        dx_names = dict(zip(N["Diagnosis"]["diagnosis"], N["Diagnosis"]["name"]))
        top = N["Diagnosis"][N["Diagnosis"]["n_cases"] > 0].sort_values("n_cases", ascending=False).head(10)
        rep += ["## Marker profiles of the 10 most frequent diagnoses", "",
                "Positive / negative counts over graph cases (a sanity check: GIST should be CD117 and DOG1 positive).",
                "", "| Diagnosis | Cases | Most tested markers (positive/negative) |", "| --- | ---: | --- |"]
        for d, n in zip(top["diagnosis"], top["n_cases"]):
            pr = prof[prof["src"] == d].sort_values("n_tested", ascending=False).head(8)
            rep.append(f"| {dx_names.get(d, d)} | {n:,} | "
                       + ", ".join(f"{m} {a}/{b}" for m, a, b in zip(pr["dst"], pr["n_pos"], pr["n_neg"])) + " |")
        rep.append("")

    meta = {"image_model": args.image_model, "text_model": args.text_model, "alt": alt,
            "mesh_desc": str(args.mesh_desc) if args.mesh_desc else None,
            "mesh_supp": str(args.mesh_supp) if args.mesh_supp else None, "fuzzy_threshold": args.fuzzy_threshold,
            "encode_dir": str(args.encode_dir), "seconds": round(time.time() - t0)}
    (out / "graph_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "graph_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
