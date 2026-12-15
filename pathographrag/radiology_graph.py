"""Build a provenance-preserving radiology case graph from the graph split."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .extract import caption_key, quote_match


def _row_map(path: Path, key: str) -> dict:
    return {value: i for i, value in enumerate(pd.read_parquet(path, columns=[key])[key])} if path.exists() else {}


def _fact_id(case_id: str, fact_type: str, evidence_id: str, text: str, attributes: tuple) -> str:
    value = "\x1f".join((case_id, fact_type, evidence_id, text, *(str(value) for value in attributes)))
    return "RF:" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def build_radiology_graph(selection_dir: Path, text_dir: Path, split_dir: Path, extract_dir: Path,
                          encode_dir: Path, image_model: str = "biomedclip", text_model: str = "medcpt") -> dict:
    selection_dir, text_dir, split_dir, extract_dir, encode_dir = map(
        Path, (selection_dir, text_dir, split_dir, extract_dir, encode_dir)
    )
    case_split = pd.read_parquet(split_dir / "case_split.parquet").set_index("case_id")["split"]
    image_split = pd.read_parquet(split_dir / "image_split.parquet").set_index("file")["split"]
    cases = pd.read_parquet(selection_dir / "radiology_cases.parquet")
    cases = cases[cases["case_id"].map(case_split).eq("graph")].copy()
    graph_case_ids = set(cases["case_id"])
    articles = pd.read_parquet(selection_dir / "radiology_articles.parquet")
    articles = articles[articles["pmcid"].isin(set(cases["pmcid"]))].copy()
    images = pd.read_parquet(selection_dir / "radiology_images.parquet")
    images = images[images["file"].map(image_split).eq("graph") & images["case_id"].isin(graph_case_ids)].copy()

    extracted = pd.read_parquet(extract_dir / "case_extraction.parquet").set_index("case_id")
    extracted = extracted.reindex(cases["case_id"])
    fact_rows = pd.read_parquet(extract_dir / "case_facts.parquet")
    fact_rows = fact_rows[fact_rows["case_id"].isin(graph_case_ids)].copy()
    sentences = pd.read_parquet(text_dir / "sentences.parquet")
    sentences = sentences[sentences["case_id"].isin(graph_case_ids)]
    captions = pd.read_parquet(text_dir / "captions.parquet")
    captions = captions[captions["case_id"].isin(graph_case_ids)]
    source_by_case = {
        cid: {f"S{int(r.sent_id)}": str(r.text) for r in group.itertuples(index=False)}
        for cid, group in sentences.groupby("case_id", sort=False)
    }
    for cid, group in captions.groupby("case_id", sort=False):
        source_by_case.setdefault(cid, {}).update(
            {f"C{int(r.caption_id)}": str(r.text) for r in group.itertuples(index=False)}
        )

    evidence_nodes, fact_nodes, support_edges = {}, {}, {}
    for row in fact_rows.itertuples(index=False):
        source = source_by_case.get(row.case_id, {}).get(row.evidence_id)
        quote = str(row.quote or "")
        if row.quote_match != "exact" or not source or not quote or quote_match(quote, source) != "exact":
            raise ValueError(f"Unverified radiology fact citation: {row.case_id} {row.evidence_id}")
        evidence_id = f"{row.case_id}::{row.evidence_id}"
        evidence_nodes.setdefault(evidence_id, {
            "evidence_id": evidence_id, "case_id": row.case_id, "source_id": row.evidence_id,
            "source_type": row.evidence_id[:1], "source_text": source,
        })
        attributes = (row.modality, row.anatomy, row.laterality, row.polarity, row.department, quote)
        fact_id = _fact_id(row.case_id, row.fact_type, row.evidence_id, str(row.text or ""), attributes)
        fact_nodes[fact_id] = {
            "fact_id": fact_id, "case_id": row.case_id, "fact_type": row.fact_type, "text": row.text,
            "modality": row.modality, "anatomy": row.anatomy, "laterality": row.laterality,
            "polarity": row.polarity, "department": row.department, "evidence_id": row.evidence_id,
            "quote": quote, "quote_match": row.quote_match,
        }
        support_edges[(fact_id, evidence_id)] = {
            "src": fact_id, "dst": evidence_id, "quote": quote, "quote_match": row.quote_match,
        }

    diagnosis_nodes, diagnosis_edges = {}, []
    verified_diagnoses = fact_rows[fact_rows["fact_type"].eq("final_diagnosis")]
    final_by_case = extracted["final_diagnosis"].to_dict()
    def normalized(value):
        return re.sub(r"\s+", " ", str(value or "")).strip().casefold()

    verified_case_ids = set()
    for case_id, group in verified_diagnoses.groupby("case_id", sort=False):
        diagnosis = final_by_case.get(case_id)
        if not diagnosis or any(normalized(row.text) != normalized(diagnosis) for row in group.itertuples()):
            raise ValueError(f"Final diagnosis does not match its cited extraction: {case_id}")
        verified_case_ids.add(case_id)
    for row in verified_diagnoses.itertuples(index=False):
        name = str(final_by_case.get(row.case_id) or "").strip()
        if not name:
            continue
        key_text = re.sub(r"\s+", " ", name).strip().casefold()
        diagnosis_id = "DX:" + hashlib.sha256(key_text.encode("utf-8")).hexdigest()[:24]
        diagnosis_nodes.setdefault(diagnosis_id, {"diagnosis_id": diagnosis_id, "name": name})
        diagnosis_edges.append({
            "src": row.case_id, "dst": diagnosis_id, "role": "final",
            "evidence_id": f"{row.case_id}::{row.evidence_id}",
        })

    images["caption_key"] = images["caption"].fillna("").map(caption_key)
    img_rows = _row_map(encode_dir / f"images_{image_model}.parquet", "file")
    cap_rows = _row_map(encode_dir / f"captions_{image_model}.parquet", "caption_key")
    img_meta = pd.read_parquet(encode_dir / f"images_{image_model}.parquet", columns=["file", "ok"])
    image_ok = dict(zip(img_meta["file"], img_meta["ok"]))
    image_nodes = pd.DataFrame({
        "file": images["file"].values, "case_id": images["case_id"].values,
        "caption": images["caption"].fillna("").values, "image_kind": images["image_kind"].values,
        "modality": images["image_subtype"].values, "anatomy": images["radiology_region"].values,
        "anatomy_granular": images["radiology_region_granular"].values, "view": images["radiology_view"].values,
        "caption_key": images["caption_key"].values,
        "emb_row": images["file"].map(lambda f: img_rows.get(f, -1)).astype(int).values,
        "caption_emb_row": images["caption_key"].map(lambda k: cap_rows.get(k, -1)).astype(int).values,
        "image_ok": images["file"].map(lambda f: bool(image_ok.get(f, False))).values,
    })

    chunks = pd.read_parquet(text_dir / "chunks.parquet")
    chunks = chunks[chunks["case_id"].isin(graph_case_ids) & chunks["split"].eq("graph")].copy()
    chunks = chunks.sort_values(["case_id", "first_sent"])
    chunks["order"] = chunks.groupby("case_id").cumcount()
    chunk_rows = _row_map(encode_dir / f"chunks_{text_model}.parquet", "chunk_id")
    chunk_nodes = chunks.assign(
        emb_row=chunks["chunk_id"].map(lambda key: chunk_rows.get(key, -1)).astype(int)
    )[["chunk_id", "case_id", "order", "first_sent", "last_sent", "text", "emb_row"]].reset_index(drop=True)

    ref_rows = pd.read_parquet(text_dir / "image_refs.parquet")
    ref_rows = ref_rows[ref_rows["file"].isin(set(image_nodes["file"])) & ref_rows["resolved"].astype(bool)]
    chunks_by_case = {cid: group for cid, group in chunk_nodes.groupby("case_id", sort=False)}
    refs = []
    for row in ref_rows.itertuples(index=False):
        group = chunks_by_case.get(row.case_id)
        if group is None or pd.isna(row.sent_id):
            continue
        hit = group[(group["first_sent"] <= row.sent_id) & (group["last_sent"] >= row.sent_id)]
        if len(hit):
            refs.append({"src": row.file, "dst": hit["chunk_id"].iat[0],
                         "mention": row.mention, "sent_id": int(row.sent_id)})

    case_nodes = pd.DataFrame({
        "case_id": cases["case_id"].values, "pmcid": cases["pmcid"].values, "split": "graph",
        "age": cases["age"].values, "gender": cases["gender"].values,
        "final_diagnosis": cases["case_id"].map(
            {case_id: final_by_case[case_id] for case_id in verified_case_ids}
        ).values,
        "diagnosis_quote_verified": cases["case_id"].isin(verified_case_ids).values,
        "n_images": cases["case_id"].map(images.groupby("case_id").size()).fillna(0).astype(int).values,
    })
    article_nodes = articles[["pmcid", "title", "year", "journal", "license"]].copy()
    article_nodes["mesh_terms"] = articles["mesh_terms"].map(
        lambda values: [str(value) for value in values] if isinstance(values, (list, np.ndarray)) else []
    )

    nodes = {
        "Article": article_nodes.reset_index(drop=True),
        "Case": case_nodes,
        "Image": image_nodes,
        "Chunk": chunk_nodes,
        "RadiologyFact": pd.DataFrame(list(fact_nodes.values()), columns=[
            "fact_id", "case_id", "fact_type", "text", "modality", "anatomy", "laterality", "polarity",
            "department", "evidence_id", "quote", "quote_match",
        ]),
        "Evidence": pd.DataFrame(list(evidence_nodes.values()),
                                 columns=["evidence_id", "case_id", "source_id", "source_type", "source_text"]),
        "RadiologyDiagnosis": pd.DataFrame(list(diagnosis_nodes.values()), columns=["diagnosis_id", "name"]),
    }
    edges = {
        "DESCRIBES": pd.DataFrame({"src": cases["pmcid"].values, "dst": case_nodes["case_id"]}),
        "HAS_IMAGE": pd.DataFrame({"src": image_nodes["case_id"], "dst": image_nodes["file"]}),
        "HAS_CHUNK": pd.DataFrame({"src": chunk_nodes["case_id"], "dst": chunk_nodes["chunk_id"],
                                   "order": chunk_nodes["order"]}),
        "REFERENCED_IN": pd.DataFrame(refs, columns=["src", "dst", "mention", "sent_id"]),
        "HAS_FACT": pd.DataFrame({"src": [r["case_id"] for r in fact_nodes.values()],
                                  "dst": [r["fact_id"] for r in fact_nodes.values()]}),
        "SUPPORTED_BY": pd.DataFrame(list(support_edges.values()),
                                     columns=["src", "dst", "quote", "quote_match"]),
        "HAS_RADIOLOGY_DIAGNOSIS": pd.DataFrame(diagnosis_edges, columns=["src", "dst", "role", "evidence_id"]),
    }
    case_markers = pd.DataFrame(columns=["case_id", "marker", "marker_type", "n_pos", "n_neg", "n_eq", "n_ns",
                                         "result", "sources"])
    fact_count = len(fact_nodes)
    return {
        "nodes": nodes, "edges": edges, "case_markers": case_markers,
        "stats": {
            "graph_cases": len(case_nodes), "extracted_cases": int(case_nodes["final_diagnosis"].notna().sum()),
            "images_with_embedding": int(((image_nodes["emb_row"] >= 0) & image_nodes["image_ok"]).sum()),
            "chunks_with_embedding": int(chunk_nodes["emb_row"].ge(0).sum()),
            "facts": fact_count,
            "exact_quotes": int(sum(row["quote_match"] == "exact" for row in fact_nodes.values())),
            "dev_test_cases_in_graph": int(case_nodes["split"].ne("graph").sum()),
        },
    }
