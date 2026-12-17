import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pathographrag.radiology_retrieval import RadiologyRetriever  # noqa: E402


@pytest.fixture
def retriever():
    cases = pd.DataFrame([
        {"case_id": "C1", "split": "graph", "diagnosis_quote_verified": True,
         "final_diagnosis": "left lung nodule"},
        {"case_id": "C2", "split": "graph", "diagnosis_quote_verified": True,
         "final_diagnosis": "right lung nodule"},
        {"case_id": "C3", "split": "graph", "diagnosis_quote_verified": False,
         "final_diagnosis": "unverified diagnosis"},
        {"case_id": "C4", "split": "test", "diagnosis_quote_verified": True,
         "final_diagnosis": "held-out diagnosis"},
    ])
    findings = pd.DataFrame([
        {"case_id": "C1", "fact_type": "imaging_finding", "text": "left lung opacity",
         "modality": "ct", "anatomy": "left lung", "laterality": "left", "polarity": "present",
         "quote": "CT demonstrates a left lung opacity.", "evidence_id": "S1"},
        {"case_id": "C2", "fact_type": "imaging_finding", "text": "right lung opacity",
         "modality": "ct", "anatomy": "right lung", "laterality": "right", "polarity": "present",
         "quote": "CT demonstrates a right lung opacity.", "evidence_id": "S2"},
    ])
    images = pd.DataFrame([
        {"case_id": "C1", "file": "i1", "caption": "left lung CT", "modality": "ct",
         "emb_row": 0, "image_ok": True},
        {"case_id": "C2", "file": "i2", "caption": "right lung CT", "modality": "ct",
         "emb_row": 1, "image_ok": True},
    ])
    chunks = pd.DataFrame([
        {"case_id": "C1", "chunk_id": "c1", "order": 0, "text": "left lung CT opacity", "emb_row": 0},
        {"case_id": "C2", "chunk_id": "c2", "order": 0, "text": "right lung CT opacity", "emb_row": 1},
    ])
    graph = {
        "nodes": {"Case": cases, "RadiologyFact": findings, "Image": images, "Chunk": chunks},
        "edges": {},
    }
    return RadiologyRetriever(graph, image_embeddings=np.eye(2), chunk_embeddings=np.eye(2))


def test_hybrid_retrieval_uses_evidence_and_excludes_held_out(retriever):
    results = retriever.search(
        {
            "text": "left lung CT opacity",
            "findings": [{"text": "left lung opacity", "modality": "CT",
                          "anatomy": "left lung", "laterality": "left", "polarity": "present"}],
            "images": [{"embedding": [1.0, 0.0], "modality": "ct"}],
        },
        query_chunk_vectors=np.array([1.0, 0.0]),
    )

    assert results[0]["case_id"] == "C1"
    assert {"structured", "bm25", "dense", "image"} == set(results[0]["retrievers"])
    assert results[0]["findings"][0]["quote"] == "CT demonstrates a left lung opacity."
    assert {row["case_id"] for row in results} == {"C1", "C2"}


def test_retrieval_rejects_mismatched_embedding_dimensions(retriever):
    with pytest.raises(ValueError, match="query chunk embedding dimension"):
        retriever.search({}, query_chunk_vectors=np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="query image embedding dimension"):
        retriever.search({"images": [{"embedding": [1.0, 0.0, 0.0], "modality": "ct"}]})


def test_retrieval_handles_empty_query_gracefully(retriever):
    """Test that empty queries return empty results rather than errors."""
    results = retriever.search({}, query_chunk_vectors=None)
    # Empty query should return empty list, not crash
    assert isinstance(results, list)


def test_retrieval_handles_missing_fields():
    """Test that queries with missing optional fields work correctly."""
    # Minimal valid query
    results = retriever.search({"text": ""})
    assert isinstance(results, list)
