import subprocess
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import build_fixture  # noqa: E402
from pathographrag import radiology as radiology_module  # noqa: E402
from pathographrag.radiology import select_radiology, write_radiology_outputs  # noqa: E402
from pathographrag.radiology_extract import build_case_items, source_map, validate_extraction  # noqa: E402


def test_select_radiology_keeps_all_same_case_evidence(tmp_path):
    root = build_fixture(tmp_path / "multicare")
    result = select_radiology(root, recover_captions=False)

    assert set(result.cases["case_id"]) == {"PMC200002_01", "PMC900009_01"}
    assert set(result.radiology_images["file"]) == {
        "PMC200002_f1_C_3_3.webp",
        "PMC900009_f1_undivided_1_1.webp",
    }
    assert len(result.case_images) == 6
    assert len(result.ancillary_images) == 4
    assert result.stats["case_image_files_found"] == 6
    assert result.stats["radiology_image_files_found"] == 2
    assert result.cases.set_index("case_id").loc["PMC200002_01", "case_text"] == \
        "A 30-year-old woman had a nodule."


def test_radiology_selection_writes_reusable_tables(tmp_path):
    root = build_fixture(tmp_path / "multicare")
    result = select_radiology(root, recover_captions=False)
    paths = write_radiology_outputs(result, tmp_path / "selected")

    cases = pd.read_parquet(paths["radiology_cases"])
    images = pd.read_parquet(paths["case_images"])
    assert len(cases) == 2 and len(images) == 6
    assert paths["radiology_conflicts"].exists()
    assert "radiology case selection" in paths["report"].read_text().lower()


def test_caption_type_hint_does_not_override_radiology_labels(tmp_path, monkeypatch):
    root = build_fixture(tmp_path / "multicare")
    classify = radiology_module.classify_images

    def add_caption_disagreement(images, **kwargs):
        classified = classify(images, **kwargs)
        idx = classified.index[classified["file"].eq("PMC200002_f1_C_3_3.webp")][0]
        classified.at[idx, "caption_image_types"] = ["endoscopy", "radiology"]
        classified.at[idx, "resolved_image_type"] = "endoscopy"
        hint_idx = classified.index[classified["file"].eq("PMC200002_f1_A_1_3.webp")][0]
        classified.at[hint_idx, "caption_image_types"] = ["radiology"]
        classified.at[hint_idx, "resolved_image_type"] = "radiology"
        return classified

    monkeypatch.setattr(radiology_module, "classify_images", add_caption_disagreement)
    result = select_radiology(root, recover_captions=False)

    image = result.radiology_images.set_index("file").loc["PMC200002_f1_C_3_3.webp"]
    assert image["resolved_image_type"] == "endoscopy"
    assert image["radiology_modality"] == "radiology"
    assert image["caption_modality_disagreement"]
    assert result.conflicts.iloc[0]["caption_disagreement_types"] == ["endoscopy"]
    hint = result.ancillary_images.set_index("file").loc["PMC200002_f1_A_1_3.webp"]
    assert hint["radiology_modality"] == "unverified_radiology_caption_hint"


def test_radiology_split_and_text_prep_preserve_captions(tmp_path):
    root = build_fixture(tmp_path / "multicare")
    selection = tmp_path / "selection"
    write_radiology_outputs(select_radiology(root, recover_captions=False), selection)
    split = tmp_path / "split"
    scripts = Path(__file__).resolve().parents[1] / "scripts"

    run_split = subprocess.run(
        [
            sys.executable, str(scripts / "02_split.py"), "--domain", "radiology",
            "--selection-dir", str(selection), "--multicare-dir", str(root),
            "--test-from-year", "2023", "--out-dir", str(split),
        ],
        capture_output=True, text=True,
    )
    assert run_split.returncode == 0, run_split.stderr
    assert pd.read_parquet(split / "case_split.parquet")["split"].notna().all()

    text = tmp_path / "text"
    run_text = subprocess.run(
        [
            sys.executable, str(scripts / "04_prepare_text.py"), "--domain", "radiology",
            "--selection-dir", str(selection), "--split-dir", str(split), "--out-dir", str(text),
        ],
        capture_output=True, text=True,
    )
    assert run_text.returncode == 0, run_text.stderr
    captions = pd.read_parquet(text / "captions.parquet")
    assert captions.groupby("case_id")["caption_id"].apply(list).to_dict() == {
        "PMC200002_01": [1, 2, 3, 4, 5],
        "PMC900009_01": [1],
    }

    encoded = tmp_path / "encoded"
    run_encode = subprocess.run(
        [
            sys.executable, str(scripts / "06_encode.py"), "--domain", "radiology",
            "--selection-dir", str(selection), "--text-dir", str(text),
            "--split-dir", str(split), "--multicare-dir", str(root),
            "--out-dir", str(encoded), "--image-model", "toy", "--text-model", "toy",
            "--device", "cpu", "--n-jobs", "0", "--text-splits", "graph,dev,test",
        ],
        capture_output=True, text=True,
    )
    assert run_encode.returncode == 0, run_encode.stderr
    image_table = pd.read_parquet(encoded / "images_toy.parquet")
    assert set(image_table["file"]) == {"PMC200002_f1_C_3_3.webp", "PMC900009_f1_undivided_1_1.webp"}
    assert image_table["image_kind"].eq("radiology").all()
    assert len(image_table) == len(np.load(encoded / "images_toy.npy"))
    assert pd.read_parquet(encoded / "captions_toy.parquet")["n_images"].sum() == 2
    chunks = pd.read_parquet(encoded / "chunks_toy.parquet")
    assert set(chunks["case_id"]).issubset(set(pd.read_parquet(split / "case_split.parquet")["case_id"]))
    assert pd.read_parquet(encoded / "captions_toy.parquet").shape[0] == len(
        np.load(encoded / "captions_toy.npy"))
    assert '"domain": "radiology"' in (encoded / "encode_meta.json").read_text()


def test_extraction_requires_source_ids_and_exact_quotes():
    sentences = pd.DataFrame({
        "case_id": ["C1", "C1"], "sent_id": [1, 2],
        "text": ["CT showed a left lower-lobe opacity.", "Biopsy confirmed adenocarcinoma."],
    })
    captions = pd.DataFrame({"case_id": ["C1"], "caption_id": [1], "text": ["Axial CT image."]})
    items, truncated = build_case_items(sentences, captions, ["C1"])
    assert "[S1] CT showed a left lower-lobe opacity." in items[0][1]
    assert "[C1] Axial CT image." in items[0][1]
    assert not truncated

    results = {"C1": {"output": {
        "final_diagnosis": "adenocarcinoma",
        "diagnosis_evidence": [{"evidence_id": "S2", "quote": "Biopsy confirmed adenocarcinoma."}],
        "differential_diagnoses": [],
        "imaging_findings": [
            {"text": "left lower-lobe opacity", "modality": "CT", "anatomy": "lower lobe",
             "laterality": "left", "polarity": "present", "evidence_id": "S1",
             "quote": "CT showed a left lower-lobe opacity."},
            {"text": "hallucinated", "modality": "MRI", "anatomy": None, "laterality": None,
             "polarity": "present", "evidence_id": "S9", "quote": "Not in the source."},
            {"text": "unsupported", "modality": "CT", "anatomy": None, "laterality": None,
             "polarity": "uncertain", "evidence_id": "S1", "quote": "This text is not in the source."},
            {"text": "approximate opacity", "modality": "CT", "anatomy": None, "laterality": None,
             "polarity": "present", "evidence_id": "S1",
             "quote": "CT showed a left lower-lobe shadow."},
        ],
        "other_evidence": [],
    }}}
    cases, facts, rejected = validate_extraction(["C1"], results, source_map(sentences, captions), set())
    assert cases.iloc[0]["final_diagnosis"] == "adenocarcinoma"
    assert set(facts["fact_type"]) == {"final_diagnosis", "imaging_finding"}
    assert facts["quote_match"].eq("exact").all()
    assert {row["reason"] for row in rejected.to_dict("records")} >= {
        "unknown_evidence_id", "quote_approximate", "quote_none",
    }


def test_final_diagnosis_requires_at_least_one_exact_evidence_quote():
    cases, facts, rejected = validate_extraction(
        ["C1"],
        {"C1": {"output": {
            "final_diagnosis": "adenocarcinoma",
            "diagnosis_evidence": [],
            "differential_diagnoses": [],
            "imaging_findings": [],
            "other_evidence": [],
        }}},
        {"C1": {"S1": "Biopsy confirmed adenocarcinoma."}},
        set(),
    )

    assert pd.isna(cases.iloc[0]["final_diagnosis"])
    assert facts.empty
    assert rejected.iloc[0]["reason"] == "diagnosis_without_evidence"
