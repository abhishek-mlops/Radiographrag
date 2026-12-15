import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pathographrag.evidence import caption_key  # noqa: E402
from pathographrag.graph import read_graph, write_graph  # noqa: E402
from pathographrag.radiology_graph import build_radiology_graph  # noqa: E402


def _write(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def test_radiology_graph_preserves_exact_evidence(tmp_path):
    selection, text, split, extract, encode = [tmp_path / name for name in
                                                ("selection", "text", "split", "extract", "encode")]
    caption = "Axial CT shows a left renal mass."
    cap_key = caption_key(caption)
    _write(pd.DataFrame([{"pmcid": "PMC1", "title": "Case", "year": 2024, "journal": "Journal",
                          "license": "CC", "mesh_terms": []}]), selection / "radiology_articles.parquet")
    _write(pd.DataFrame([
        {"case_id": "PMC1_01", "pmcid": "PMC1", "age": 60, "gender": "female"},
        {"case_id": "PMC1_02", "pmcid": "PMC1", "age": 70, "gender": "male"},
    ]),
           selection / "radiology_cases.parquet")
    _write(pd.DataFrame([{"file": "image.webp", "case_id": "PMC1_01", "caption": caption,
                          "image_kind": "radiology", "image_subtype": "ct", "radiology_region": "kidney",
                          "radiology_region_granular": "left kidney", "radiology_view": "axial"}]),
           selection / "radiology_images.parquet")
    _write(pd.DataFrame([
        {"case_id": "PMC1_01", "split": "graph"},
        {"case_id": "PMC1_02", "split": "graph"},
    ]), split / "case_split.parquet")
    _write(pd.DataFrame([{"file": "image.webp", "split": "graph"}]), split / "image_split.parquet")
    _write(pd.DataFrame([{"case_id": "PMC1_01", "sent_id": 1, "text": "A left renal mass was identified.",
                          "split": "graph"}]), text / "sentences.parquet")
    _write(pd.DataFrame([{"case_id": "PMC1_01", "caption_id": 1, "file": "image.webp", "text": caption,
                          "split": "graph"}]), text / "captions.parquet")
    _write(pd.DataFrame([{"chunk_id": "PMC1_01_0001", "case_id": "PMC1_01", "first_sent": 1,
                          "last_sent": 1, "text": "A left renal mass was identified.", "split": "graph"}]),
           text / "chunks.parquet")
    _write(pd.DataFrame([{"file": "image.webp", "case_id": "PMC1_01", "mention": "Figure 1",
                          "sent_id": 1, "resolved": True, "split": "graph"}]), text / "image_refs.parquet")
    _write(pd.DataFrame([{"case_id": "PMC1_01", "final_diagnosis": "renal cell carcinoma",
                          "error": None, "truncated": False}]), extract / "case_extraction.parquet")
    _write(pd.DataFrame([{
        "case_id": "PMC1_01", "fact_type": "imaging_finding", "text": "left renal mass",
        "modality": "ct", "anatomy": "left kidney", "laterality": "left", "polarity": "present",
        "department": None, "evidence_id": "C1", "quote": caption, "quote_match": "exact",
    }, {
        "case_id": "PMC1_01", "fact_type": "final_diagnosis", "text": "renal cell carcinoma",
        "modality": None, "anatomy": None, "laterality": None, "polarity": None, "department": None,
        "evidence_id": "S1", "quote": "A left renal mass was identified.", "quote_match": "exact",
    }]), extract / "case_facts.parquet")
    _write(pd.DataFrame([{"file": "image.webp", "ok": True}]), encode / "images_biomedclip.parquet")
    _write(pd.DataFrame([{"caption_key": cap_key}]), encode / "captions_biomedclip.parquet")
    _write(pd.DataFrame([{"chunk_id": "PMC1_01_0001"}]), encode / "chunks_medcpt.parquet")

    graph = build_radiology_graph(selection, text, split, extract, encode)

    assert graph["stats"]["exact_quotes"] == 2
    assert graph["stats"]["dev_test_cases_in_graph"] == 0
    assert len(graph["edges"]["DESCRIBES"]) == 2
    unextracted = graph["nodes"]["Case"].set_index("case_id").loc["PMC1_02"]
    assert pd.isna(unextracted["final_diagnosis"]) and not unextracted["diagnosis_quote_verified"]
    assert graph["edges"]["SUPPORTED_BY"]["quote"].tolist() == [
        caption, "A left renal mass was identified."
    ]
    assert graph["edges"]["HAS_RADIOLOGY_DIAGNOSIS"]["role"].tolist() == ["final"]
    out = tmp_path / "graph"
    write_graph(graph, out)
    loaded = read_graph(out)
    assert len(loaded["nodes"]["Evidence"]) == 2
    assert len(loaded["edges"]["SUPPORTED_BY"]) == 2

    bad_facts = pd.read_parquet(extract / "case_facts.parquet")
    bad_facts.loc[0, "quote"] = "paraphrased quote"
    _write(bad_facts, extract / "case_facts.parquet")
    with pytest.raises(ValueError, match="Unverified radiology fact citation"):
        build_radiology_graph(selection, text, split, extract, encode)
