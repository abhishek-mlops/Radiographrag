"""Step 7: assemble the case graph as node and edge tables (graph split only).

Nodes: Article, Case, Image, Chunk, Stain, Marker, Finding, Diagnosis, Organ.
Edges: DESCRIBES (Article->Case), HAS_IMAGE, HAS_CHUNK, REFERENCED_IN (Image->Chunk), STAINED_WITH,
POSITIVE_FOR / NEGATIVE_FOR / EQUIVOCAL_FOR / TESTED_FOR (Image or Case -> Marker; TESTED_FOR = named
without a result), SHOWS (Image->Finding), HAS_FINDING (Case->Finding), DIAGNOSED_WITH (Case->Diagnosis,
final or differential), LOCATED_IN (Case->Organ), IS_A (Stain, Diagnosis, Organ hierarchies) and
MARKER_PROFILE (Diagnosis->Marker: how often graph cases with that diagnosis are positive / negative).

Dev and test cases never enter the graph. The tables are written as parquet (the canonical form, loaded
into Neo4j by step 8); embedding rows refer to the step 6 .npy files.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .diagnosis import abbreviations, expand_abbreviations, tokens
from .mesh import best_link, link_diagnosis

RESULT_EDGE = {"positive": "POSITIVE_FOR", "negative": "NEGATIVE_FOR", "equivocal": "EQUIVOCAL_FOR",
               "not_stated": "TESTED_FOR"}
QUOTE_CONFIDENCE = {"exact": 1.0, "approximate": 0.8}
# Stain names from captions (step 5) -> MultiCaRe stain class
CAPTION_STAIN_CLASS = {
    "H&E": "h&e", "IHC": "ihc", "IF": "immunofluorescence", "FISH": "fish", "PAS": "pas", "PAS-D": "pas",
    "PASM": "methenamine_silver", "GMS": "methenamine_silver", "silver stain": "methenamine_silver",
    "Congo red": "congo_red", "Masson trichrome": "masson_trichrome", "Giemsa": "giemsa", "MGG": "giemsa",
    "Wright-Giemsa": "giemsa", "Diff-Quik": "giemsa", "Gram": "gram", "AFB stain": "acid_fast",
    "alcian blue": "alcian_blue", "EVG": "van_gieson", "Papanicolaou": "papanicolaou",
}
STAIN_NAMES = {
    "acid_fast": "Acid-fast (Ziehl-Neelsen)", "alcian_blue": "Alcian blue", "congo_red": "Congo red", "fish": "FISH",
    "giemsa": "Giemsa", "gram": "Gram", "h&e": "H&E", "immunostaining": "Immunostaining", "ihc": "IHC",
    "immunofluorescence": "Immunofluorescence", "masson_trichrome": "Masson trichrome",
    "methenamine_silver": "Methenamine silver", "methylene_blue": "Methylene blue", "papanicolaou": "Papanicolaou",
    "pas": "PAS", "van_gieson": "Van Gieson", "special_stain": "Other special stain",
}
STAIN_PARENTS = {"ihc": "immunostaining", "immunofluorescence": "ihc"}


def finding_key(text: str) -> str | None:
    words = tokens(text)
    return " ".join(words) if 0 < len(words) <= 12 else None


def _row_map(path: Path, key: str) -> dict:
    return {k: i for i, k in enumerate(pd.read_parquet(path, columns=[key])[key])} if path.exists() else {}


def consolidate_markers(rows: pd.DataFrame) -> pd.DataFrame:
    """Per case and marker, over image and case-text results: counts and one consolidated result
    (positive, negative, conflicting = both seen, equivocal, tested = named without a result)."""
    if not len(rows):
        return pd.DataFrame(columns=["case_id", "marker", "marker_type", "n_pos", "n_neg", "n_eq", "n_ns",
                                     "result", "sources"])
    r = rows.assign(pos=rows["result"].eq("positive"), neg=rows["result"].eq("negative"),
                    eq=rows["result"].eq("equivocal"), ns=rows["result"].eq("not_stated"))
    g = r.groupby(["case_id", "marker"]).agg(
        marker_type=("marker_type", "first"), n_pos=("pos", "sum"), n_neg=("neg", "sum"), n_eq=("eq", "sum"),
        n_ns=("ns", "sum"), sources=("source", lambda s: sorted(set(s)))).reset_index()
    g["result"] = np.select(
        [(g.n_pos > 0) & (g.n_neg > 0), g.n_pos > 0, g.n_neg > 0, g.n_eq > 0],
        ["conflicting", "positive", "negative", "equivocal"], default="tested")
    for c in ("n_pos", "n_neg", "n_eq", "n_ns"):
        g[c] = g[c].astype(int)
    return g


def build_graph(sel_dir: Path, text_dir: Path, split_dir: Path, extract_dir: Path, encode_dir: Path,
                dx_linker=None, organ_linker=None, vocab=None, image_model: str = "conch",
                text_model: str = "medcpt", alt_image_dirs: dict | None = None) -> dict:
    """Returns {"nodes": {label: df}, "edges": {type: df}, "case_markers": df, "stats": dict}."""
    sel_dir, text_dir, split_dir, extract_dir, encode_dir = map(Path, (sel_dir, text_dir, split_dir, extract_dir,
                                                                       encode_dir))
    case_split = pd.read_parquet(split_dir / "case_split.parquet").set_index("case_id")["split"]
    image_split = pd.read_parquet(split_dir / "image_split.parquet").set_index("file")["split"]
    cases = pd.read_parquet(sel_dir / "pathology_cases.parquet")
    cases = cases[cases["case_id"].map(case_split).eq("graph")].copy()
    graph_cases = set(cases["case_id"])
    articles = pd.read_parquet(sel_dir / "pathology_articles.parquet")
    images = pd.read_parquet(sel_dir / "pathology_images.parquet")
    images = images[images["file"].map(image_split).eq("graph") & images["case_id"].isin(graph_cases)].copy()
    ext_cases = pd.read_parquet(extract_dir / "case_extraction.parquet").set_index("case_id")
    cap = pd.read_parquet(extract_dir / "caption_extraction.parquet").set_index("file")
    chunks = pd.read_parquet(text_dir / "chunks.parquet")
    chunks = chunks[chunks["case_id"].isin(graph_cases)].copy()
    refs = pd.read_parquet(text_dir / "image_refs.parquet")

    # -- Article, Case ---------------------------------------------------------------------------------
    art = articles[articles["pmcid"].isin(set(cases["pmcid"]))]
    art_nodes = pd.DataFrame({
        "pmcid": art["pmcid"], "title": art.get("title"), "year": art.get("year"), "journal": art.get("journal"),
        "license": art.get("license"),
        "mesh_terms": art["mesh_terms"].map(lambda x: [str(t) for t in x] if isinstance(x, (list, np.ndarray)) else [])
        if "mesh_terms" in art else [[]] * len(art)})
    e = ext_cases.reindex(cases["case_id"])
    case_nodes = pd.DataFrame({
        "case_id": cases["case_id"].values, "pmcid": cases["pmcid"].values, "age": cases["age"].values,
        "gender": cases["gender"].values, "split": "graph",
        "final_diagnosis": e["final_diagnosis"].values, "diagnosis_stated": e["diagnosis_stated"].fillna(False).values,
        "diagnosis_basis": e["diagnosis_basis"].values, "pathology_based": e["pathology_based"].fillna(False).values,
        "veterinary": e["veterinary"].fillna(False).values, "primary_site": e["primary_site"].values,
        "n_images": cases["case_id"].map(images.groupby("case_id").size()).fillna(0).astype(int).values,
    })

    # -- Image ------------------------------------------------------------------------------------------
    img_row = _row_map(encode_dir / f"images_{image_model}.parquet", "file")
    cap_row = _row_map(encode_dir / f"captions_{image_model}.parquet", "caption_key")
    alt_rows = {m: _row_map(Path(d) / f"images_{m}.parquet", "file") for m, d in (alt_image_dirs or {}).items()}
    ok = {}
    if (encode_dir / f"images_{image_model}.parquet").exists():
        t = pd.read_parquet(encode_dir / f"images_{image_model}.parquet", columns=["file", "ok"])
        ok = dict(zip(t["file"], t["ok"]))
    c = cap.reindex(images["file"])
    img_nodes = pd.DataFrame({
        "file": images["file"].values, "case_id": images["case_id"].values, "caption": images["caption"].fillna("").values,
        "stain_primary": images["stain_primary"].values, "stain_source": images["stain_source"].values,
        "image_kind": images["image_kind"].values, "tier": images["tier"].values,
        "caption_evidence": images["caption_evidence"].values, "is_undivided": images["is_undivided"].values,
        "magnification": c["magnification"].values, "caption_site": c["site"].values,
        "describes_other_modality": c["describes_other_modality"].values,
        "caption_key": c["caption_key"].values,
        "emb_row": images["file"].map(lambda f: img_row.get(f, -1)).astype(int).values,
        "caption_emb_row": c["caption_key"].map(lambda k: cap_row.get(k, -1)).astype(int).values,
        "image_ok": images["file"].map(lambda f: bool(ok.get(f, False))).values,
    })
    for m, rows in alt_rows.items():
        img_nodes[f"emb_row_{m}"] = img_nodes["file"].map(lambda f, r=rows: r.get(f, -1)).astype(int)

    # -- Chunk ------------------------------------------------------------------------------------------
    ch_row = _row_map(encode_dir / f"chunks_{text_model}.parquet", "chunk_id")
    mask = {cid: set(m) for cid, m in ext_cases["mask_sentences"].items()} if "mask_sentences" in ext_cases else {}
    chunks = chunks.sort_values(["case_id", "first_sent"])
    chunks["order"] = chunks.groupby("case_id").cumcount()
    chunk_nodes = pd.DataFrame({
        "chunk_id": chunks["chunk_id"].values, "case_id": chunks["case_id"].values, "order": chunks["order"].values,
        "first_sent": chunks["first_sent"].values, "last_sent": chunks["last_sent"].values,
        "text": chunks["text"].values,
        "has_diagnosis": [bool(mask.get(cid, set()) & set(range(a, b + 1)))
                          for cid, a, b in zip(chunks["case_id"], chunks["first_sent"], chunks["last_sent"])],
        "emb_row": chunks["chunk_id"].map(lambda k: ch_row.get(k, -1)).astype(int).values,
    })

    # -- structural edges --------------------------------------------------------------------------------
    edges = {
        "DESCRIBES": pd.DataFrame({"src": case_nodes["pmcid"], "dst": case_nodes["case_id"]}),
        "HAS_IMAGE": pd.DataFrame({"src": img_nodes["case_id"], "dst": img_nodes["file"]}),
        "HAS_CHUNK": pd.DataFrame({"src": chunk_nodes["case_id"], "dst": chunk_nodes["chunk_id"],
                                   "order": chunk_nodes["order"]}),
    }
    r = refs[refs["file"].isin(set(img_nodes["file"])) & refs["resolved"].astype(bool) & refs["sent_id"].notna()]
    by_case = {cid: g for cid, g in chunk_nodes.groupby("case_id")}
    ref_rows = []
    for f, cid, sid, mention in zip(r["file"], r["case_id"], r["sent_id"], r["mention"]):
        g = by_case.get(cid)
        if g is not None:
            hit = g[(g["first_sent"] <= sid) & (g["last_sent"] >= sid)]
            if len(hit):
                ref_rows.append({"src": f, "dst": hit["chunk_id"].iat[0], "mention": mention, "sent_id": int(sid)})
    edges["REFERENCED_IN"] = pd.DataFrame(ref_rows, columns=["src", "dst", "mention", "sent_id"]).drop_duplicates(
        ["src", "dst"])

    # -- Stain ---------------------------------------------------------------------------------------------
    st_rows = []
    for f, stains, src, conflict in zip(images["file"], images["stains"], images["stain_source"],
                                         images["stain_conflict"]):
        for s in (list(stains) if isinstance(stains, (list, np.ndarray)) else []):
            st_rows.append({"src": f, "dst": str(s), "source": f"label_{src}", "conflict": bool(conflict)})
    cap_stains = cap.reindex(images["file"])["stains"] if "stains" in cap else pd.Series(dtype=object)
    special = set()
    for f, names in zip(images["file"], cap_stains):
        for n in (list(names) if isinstance(names, (list, np.ndarray)) else []):
            cls = CAPTION_STAIN_CLASS.get(n)
            if cls:
                st_rows.append({"src": f, "dst": cls, "source": "caption_extraction", "conflict": False})
            elif n in _histochemical_names():
                special.add(n)
                st_rows.append({"src": f, "dst": n, "source": "caption_extraction", "conflict": False})
    stained = pd.DataFrame(st_rows, columns=["src", "dst", "source", "conflict"])
    stained = stained.sort_values("source").drop_duplicates(["src", "dst"])   # label_* before caption_extraction
    stain_nodes = pd.DataFrame(
        [{"stain": k, "name": v, "kind": "class"} for k, v in STAIN_NAMES.items()]
        + [{"stain": s, "name": s, "kind": "special"} for s in sorted(special)])
    stain_isa = [(c, p) for c, p in STAIN_PARENTS.items()] + [(s, "special_stain") for s in sorted(special)]
    edges["STAINED_WITH"] = stained

    # -- Marker edges ----------------------------------------------------------------------------------------
    im = pd.read_parquet(extract_dir / "image_markers.parquet")
    im = im[im["file"].isin(set(img_nodes["file"]))]
    cm = pd.read_parquet(extract_dir / "case_markers.parquet")
    cm = cm[cm["case_id"].isin(graph_cases)]
    marker_edge_rows = []
    for src_label, df, key in (("Image", im, "file"), ("Case", cm, "case_id")):
        for row in df.itertuples(index=False):
            marker_edge_rows.append({
                "src_label": src_label, "src": getattr(row, key), "dst": row.marker, "type": RESULT_EDGE[row.result],
                "result": row.result, "extent": row.extent, "percent": None if pd.isna(row.percent) else float(row.percent),
                "source": row.source, "sent_id": int(row.sent_id) if src_label == "Case" and pd.notna(row.sent_id) else None,
                "quote": row.quote, "quote_match": row.quote_match,
                "confidence": QUOTE_CONFIDENCE.get(row.quote_match, 0.5), "case_id": row.case_id,
                "marker_type": row.marker_type})
    marker_edges = pd.DataFrame(marker_edge_rows, columns=[
        "src_label", "src", "dst", "type", "result", "extent", "percent", "source", "sent_id", "quote", "quote_match",
        "confidence", "case_id", "marker_type"])
    for t in RESULT_EDGE.values():
        edges[t] = marker_edges[marker_edges["type"] == t].drop(columns=["type"]).reset_index(drop=True)
    marker_nodes = (marker_edges.groupby("dst").agg(marker_type=("marker_type", lambda s: Counter(s).most_common(1)[0][0]),
                                                     n_results=("dst", "size")).reset_index()
                    .rename(columns={"dst": "marker"})) if len(marker_edges) else pd.DataFrame(
        columns=["marker", "marker_type", "n_results"])
    case_markers = consolidate_markers(marker_edges.rename(columns={"dst": "marker"}))
    img_pn = marker_edges[(marker_edges["src_label"] == "Image") & marker_edges["result"].isin(["positive", "negative"])]
    img_conflicts = (img_pn.groupby(["src", "dst"])["result"].nunique() > 1)
    img_conflicts = img_conflicts[img_conflicts].reset_index()[["src", "dst"]]

    # -- Finding -------------------------------------------------------------------------------------------
    f_text, shows, has_f = Counter(), [], []
    first_form = {}
    for f, items in zip(images["file"], cap.reindex(images["file"])["findings"] if "findings" in cap else []):
        for t in (list(items) if isinstance(items, (list, np.ndarray)) else []):
            k = finding_key(t)
            if k:
                f_text[k] += 1
                first_form.setdefault(k, str(t))
                shows.append({"src": f, "dst": k, "source": "caption"})
    cf = pd.read_parquet(extract_dir / "case_findings.parquet")
    cf = cf[cf["case_id"].isin(graph_cases)]
    sent_images = r.groupby(["case_id", "sent_id"])["file"].apply(list).to_dict() if len(r) else {}
    for cid, sid, t in zip(cf["case_id"], cf["sent_id"], cf["text"]):
        k = finding_key(t)
        if not k:
            continue
        f_text[k] += 1
        first_form.setdefault(k, str(t))
        has_f.append({"src": cid, "dst": k, "sent_id": int(sid) if pd.notna(sid) else None})
        for f in sent_images.get((cid, sid), []) if pd.notna(sid) else []:
            shows.append({"src": f, "dst": k, "source": "case_text"})
    finding_nodes = pd.DataFrame({"finding": list(f_text), "text": [first_form[k] for k in f_text],
                                  "n": [f_text[k] for k in f_text]})
    edges["SHOWS"] = pd.DataFrame(shows, columns=["src", "dst", "source"]).drop_duplicates(["src", "dst"])
    edges["HAS_FINDING"] = pd.DataFrame(has_f, columns=["src", "dst", "sent_id"]).drop_duplicates(["src", "dst"])

    # -- Diagnosis, Organ -----------------------------------------------------------------------------------
    dx_rows, dx_nodes = [], {}
    def node_for(text, hit):
        if hit:
            dx_nodes.setdefault(hit["ui"], {"diagnosis": hit["ui"], "name": hit["name"], "mesh_ui": hit["ui"],
                                            "source": "mesh"})
            return hit["ui"], hit["method"], hit["score"]
        key = " ".join(tokens(text))
        if not key:
            return None, None, None
        did = f"TXT:{key}"
        dx_nodes.setdefault(did, {"diagnosis": did, "name": str(text), "mesh_ui": None, "source": "text"})
        return did, "text", None

    case_text = dict(zip(cases["case_id"], cases["case_text"].fillna(""))) if "case_text" in cases else {}
    for cid, dx, diffs in zip(case_nodes["case_id"], case_nodes["final_diagnosis"],
                              e["differential_diagnoses"].values):
        local = {sf: lf for sf, lf in abbreviations(case_text.get(cid, ""))}
        finals = []
        parts = link_diagnosis(dx_linker, str(dx), local) if isinstance(dx, str) and dx.strip() else []
        for i, (text, hit) in enumerate(parts):
            did, method, score = node_for(text, hit)
            if did and did not in finals:
                finals.append(did)
                dx_rows.append({"src": cid, "dst": did, "role": "final", "part": i, "text": text,
                                "link_method": method, "link_score": score})
        for d in (list(diffs) if isinstance(diffs, (list, np.ndarray)) else []):
            did, method, score = node_for(str(d), best_link(dx_linker, [str(d), expand_abbreviations(str(d), local)]))
            if did and did not in finals:
                dx_rows.append({"src": cid, "dst": did, "role": "differential", "part": None, "text": str(d),
                                "link_method": method, "link_score": score})
    edges["DIAGNOSED_WITH"] = pd.DataFrame(dx_rows, columns=["src", "dst", "role", "part", "text", "link_method",
                                                             "link_score"]).drop_duplicates(["src", "dst", "role"])
    organ_rows, organ_nodes = [], {}
    for cid, site in zip(case_nodes["case_id"], case_nodes["primary_site"]):
        if organ_linker is not None and isinstance(site, str) and site.strip():
            hit = organ_linker.link(site)
            if hit:
                organ_nodes.setdefault(hit["ui"], {"organ": hit["ui"], "name": hit["name"], "mesh_ui": hit["ui"]})
                organ_rows.append({"src": cid, "dst": hit["ui"], "text": site, "link_method": hit["method"],
                                   "link_score": hit["score"]})
    edges["LOCATED_IN"] = pd.DataFrame(organ_rows, columns=["src", "dst", "text", "link_method", "link_score"])

    # -- IS_A ----------------------------------------------------------------------------------------------
    isa = [{"label": "Stain", "src": c_, "dst": p_, "source": "MultiCaRe taxonomy"} for c_, p_ in stain_isa]
    if vocab is not None:
        for label, nodes, key in (("Diagnosis", dx_nodes, "diagnosis"), ("Organ", organ_nodes, "organ")):
            mesh_ids = [k for k, v in nodes.items() if v.get("mesh_ui")]
            for child, parent in vocab.is_a_closure(mesh_ids):
                isa.append({"label": label, "src": child, "dst": parent, "source": "MeSH"})
                if parent not in nodes:
                    nodes[parent] = {key: parent, "name": vocab.name.get(parent, parent), "mesh_ui": parent,
                                     "source": "mesh_ancestor"} if label == "Diagnosis" else \
                        {key: parent, "name": vocab.name.get(parent, parent), "mesh_ui": parent}
    edges["IS_A"] = pd.DataFrame(isa, columns=["label", "src", "dst", "source"]).drop_duplicates()
    dx_df = pd.DataFrame(list(dx_nodes.values()), columns=["diagnosis", "name", "mesh_ui", "source"])
    finals_df = edges["DIAGNOSED_WITH"][edges["DIAGNOSED_WITH"]["role"] == "final"]
    dx_df["n_cases"] = dx_df["diagnosis"].map(finals_df.groupby("dst")["src"].nunique()).fillna(0).astype(int)
    organ_df = pd.DataFrame(list(organ_nodes.values()), columns=["organ", "name", "mesh_ui"])

    # -- MARKER_PROFILE ----------------------------------------------------------------------------------------
    prof = finals_df[["src", "dst"]].rename(columns={"src": "case_id", "dst": "diagnosis"}).merge(
        case_markers[["case_id", "marker", "result"]], on="case_id")
    if len(prof):
        p = prof.assign(pos=prof["result"].eq("positive"), neg=prof["result"].eq("negative"),
                        conf=prof["result"].eq("conflicting"), eq=prof["result"].eq("equivocal"))
        p = p.groupby(["diagnosis", "marker"]).agg(n_pos=("pos", "sum"), n_neg=("neg", "sum"),
                                                   n_conflicting=("conf", "sum"), n_equivocal=("eq", "sum"),
                                                   n_tested=("case_id", "nunique")).reset_index()
        p["n_cases"] = p["diagnosis"].map(dx_df.set_index("diagnosis")["n_cases"]).fillna(0).astype(int)
        for col in ("n_pos", "n_neg", "n_conflicting", "n_equivocal", "n_tested"):
            p[col] = p[col].astype(int)
        p["share_pos"] = (p["n_pos"] / p["n_tested"]).round(3)
    else:
        p = pd.DataFrame(columns=["diagnosis", "marker", "n_pos", "n_neg", "n_conflicting", "n_equivocal", "n_tested",
                                  "n_cases", "share_pos"])
    edges["MARKER_PROFILE"] = p.rename(columns={"diagnosis": "src", "marker": "dst"})

    nodes = {"Article": art_nodes.reset_index(drop=True), "Case": case_nodes, "Image": img_nodes, "Chunk": chunk_nodes,
             "Stain": stain_nodes, "Marker": marker_nodes, "Finding": finding_nodes, "Diagnosis": dx_df,
             "Organ": organ_df}
    stats = {
        "image_conflicts": img_conflicts, "dev_test_leak": {
            "cases": int((~case_nodes["case_id"].map(case_split).eq("graph")).sum()),
            "images": int((~img_nodes["file"].map(image_split).eq("graph")).sum())},
    }
    return {"nodes": nodes, "edges": edges, "case_markers": case_markers, "stats": stats}


def _histochemical_names() -> set:
    from .markers import HISTOCHEMICAL_NAMES
    return HISTOCHEMICAL_NAMES


NODE_KEYS = {"Article": "pmcid", "Case": "case_id", "Image": "file", "Chunk": "chunk_id", "Stain": "stain",
             "Marker": "marker", "Finding": "finding", "Diagnosis": "diagnosis", "Organ": "organ",
             "RadiologyFact": "fact_id", "Evidence": "evidence_id", "RadiologyDiagnosis": "diagnosis_id"}
EDGE_ENDS = {  # type -> (source label, target label); IS_A and marker edges carry their own labels
    "DESCRIBES": ("Article", "Case"), "HAS_IMAGE": ("Case", "Image"), "HAS_CHUNK": ("Case", "Chunk"),
    "REFERENCED_IN": ("Image", "Chunk"), "STAINED_WITH": ("Image", "Stain"), "SHOWS": ("Image", "Finding"),
    "HAS_FINDING": ("Case", "Finding"), "DIAGNOSED_WITH": ("Case", "Diagnosis"), "LOCATED_IN": ("Case", "Organ"),
    "MARKER_PROFILE": ("Diagnosis", "Marker"),
    "HAS_FACT": ("Case", "RadiologyFact"), "SUPPORTED_BY": ("RadiologyFact", "Evidence"),
    "HAS_RADIOLOGY_DIAGNOSIS": ("Case", "RadiologyDiagnosis"),
    "POSITIVE_FOR": (None, "Marker"), "NEGATIVE_FOR": (None, "Marker"), "EQUIVOCAL_FOR": (None, "Marker"),
    "TESTED_FOR": (None, "Marker"), "IS_A": (None, None),
}


def write_graph(g: dict, out: Path) -> None:
    out = Path(out)
    (out / "nodes").mkdir(parents=True, exist_ok=True)
    (out / "edges").mkdir(parents=True, exist_ok=True)
    for label, df in g["nodes"].items():
        df.to_parquet(out / "nodes" / f"{label}.parquet", index=False)
    for t, df in g["edges"].items():
        df.to_parquet(out / "edges" / f"{t}.parquet", index=False)
    g["case_markers"].to_parquet(out / "case_marker_summary.parquet", index=False)


def read_graph(out: Path) -> dict:
    out = Path(out)
    return {"nodes": {p.stem: pd.read_parquet(p) for p in sorted((out / "nodes").glob("*.parquet"))},
            "edges": {p.stem: pd.read_parquet(p) for p in sorted((out / "edges").glob("*.parquet"))}}
