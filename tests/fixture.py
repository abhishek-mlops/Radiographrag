"""A tiny fake MultiCaRe release with the same file formats as the real one.

Each image row exercises one edge case of the step-1 selection logic. Images
whose released caption labels are [] while the caption itself names a type
mimic the real release, which empties caption labels that conflict with ML.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ARTICLES = [
    {"pmcid": "PMC100001", "year": "2015", "license": "CC BY", "title": "Spindle cell tumour of the thigh",
     "journal": "J Case Rep", "keywords": ["sarcoma"], "mesh_terms": ["Sarcoma"], "authors": ["A B", "C D"]},
    {"pmcid": "PMC200002", "year": "2021", "license": "CC BY-NC", "title": "Cutaneous lesion",
     "journal": "Derm Rep", "keywords": [], "mesh_terms": ["Skin Neoplasms"], "authors": ["E F"]},
    {"pmcid": "PMC300003", "year": "2019", "license": "CC BY", "title": "Renal amyloidosis",
     "journal": "Nephro Rep", "keywords": ["amyloid"], "mesh_terms": [], "authors": ["G H"]},
    {"pmcid": "PMC900009", "year": "2023", "license": "CC0", "title": "Rib fracture",
     "journal": "Rad Rep", "keywords": [], "mesh_terms": [], "authors": ["I J"]},
]

CASES = {
    "PMC100001": [
        {"case_id": "PMC100001_01", "case_text": "A 45-year-old man had a thigh mass (Figure 1A). CD34 positive.",
         "age": 45, "gender": "Male"},
        {"case_id": "PMC100001_02", "case_text": "A 60-year-old woman had a rash (Figure 3).",
         "age": 60, "gender": "Female"},
    ],
    "PMC200002": [
        {"case_id": "PMC200002_01", "case_text": "A 30-year-old woman had a nodule.", "age": 30, "gender": "Female"},
    ],
    "PMC300003": [
        {"case_id": "PMC300003_01", "case_text": "", "age": None, "gender": "Unknown"},
    ],
    "PMC900009": [
        {"case_id": "PMC900009_01", "case_text": "A 70-year-old man fell.", "age": 70, "gender": "Male"},
    ],
}

# file, patient_id, released caption labels, ML labels, image_type, image_subtype,
# case_substring, component, write file to disk, caption
IMAGES = [
    ("PMC100001_f1_A_1_2.webp", "PMC100001_01", ["pathology", "h&e"], ["pathology", "h&e"],
     "pathology", "h&e", ["(Figure 1A)"], "A", True, "Spindle cell tumour (H&E, ×200)."),
    ("PMC100001_f1_B_2_2.webp", "PMC100001_01", ["pathology", "immunostaining", "ihc"], ["pathology", "immunostaining"],
     "pathology", "immunostaining", [], "B", True,
     "Immunohistochemistry: tumour cells are diffusely positive for CD34."),
    ("PMC100001_f3_undivided_1_1.webp", "PMC100001_02", ["pathology", "congo_red"],
     ["medical_photograph", "skin_photograph"], "medical_photograph", "skin_photograph", ["(Figure 3)"],
     "undivided", True, "Congo red stain of the biopsy."),
    ("PMC200002_f1_A_1_3.webp", "PMC200002_01", [], ["pathology", "h&e"],
     "pathology", "h&e", [], "A", True, "Same lesion, follow-up."),
    ("PMC200002_f1_B_2_3.webp", "PMC200002_01", ["medical_photograph", "skin_photograph"], ["pathology", "immunostaining"],
     "pathology", "immunostaining", [], "B", True, "Clinical photograph of the skin lesion."),
    ("PMC200002_f1_C_3_3.webp", "PMC200002_01", ["radiology", "ct"], ["radiology", "ct", "thorax"],
     "radiology", "ct", [], "C", True, "Axial CT of the chest."),
    ("PMC300003_f2_undivided_1_1.webp", "PMC300003_01", ["pas"], ["pathology", "pas"],
     "pathology", "pas", [], "undivided", True, "PAS staining of the glomeruli."),
    ("PMC300003_f3_A_1_2.webp", "PMC300003_01", ["pathology", "h&e"], ["pathology", "giemsa"],
     "pathology", "giemsa", [], "A", True, "Renal biopsy, H&E stain."),
    ("PMC300003_f3_B_2_2.webp", "PMC300003_01", ["pathology", "h&e", "congo_red"], ["pathology", "h&e"],
     "pathology", "h&e", [], "B", False, "H&E and Congo red stains."),  # file deliberately missing on disk
    ("PMC400004_f1_undivided_1_1.webp", "PMC400004_01", ["pathology", "h&e"], ["pathology", "h&e"],
     "pathology", "h&e", [], "undivided", True, "H&E stain."),  # case and article absent
    ("PMC900009_f1_undivided_1_1.webp", "PMC900009_01", ["radiology", "x_ray"], ["radiology", "x_ray", "thorax"],
     "radiology", "x_ray", [], "undivided", True, "Chest X-ray."),
    # released caption labels emptied by reconciliation, as in the real release:
    ("PMC200002_f2_A_1_2.webp", "PMC200002_01", [], ["medical_photograph", "skin_photograph"],
     "medical_photograph", "skin_photograph", [], "A", True, "Histopathology showing spindle cells (H&E, ×200)."),
    ("PMC200002_f2_B_2_2.webp", "PMC200002_01", [], ["pathology", "h&e"],
     "pathology", "h&e", [], "B", True, "Clinical photograph of the nodule on the forearm."),
    ("PMC100001_f4_undivided_1_1.webp", "PMC100001_02", [], ["pathology", "immunostaining"],
     "pathology", "immunostaining", [], "undivided", True, "Section stained with H&E."),
]

EXPECTED_TIER = {
    "PMC100001_f1_A_1_2.webp": "A_agree",
    "PMC100001_f1_B_2_2.webp": "A_agree",
    "PMC100001_f3_undivided_1_1.webp": "B_caption_only",
    "PMC200002_f1_A_1_3.webp": "C_ml_only_no_caption_type",
    "PMC200002_f1_B_2_3.webp": "D_ml_only_caption_conflict",
    "PMC300003_f2_undivided_1_1.webp": "A_agree",
    "PMC300003_f3_A_1_2.webp": "A_agree",
    "PMC300003_f3_B_2_2.webp": "A_agree",
    "PMC400004_f1_undivided_1_1.webp": "A_agree",
    "PMC200002_f2_A_1_2.webp": "B_caption_only",
    "PMC200002_f2_B_2_2.webp": "D_ml_only_caption_conflict",
    "PMC100001_f4_undivided_1_1.webp": "A_agree",
}
RECOVERED = {"PMC200002_f2_A_1_2.webp", "PMC200002_f2_B_2_2.webp", "PMC100001_f4_undivided_1_1.webp"}


def _image_bytes(i: int) -> bytes:
    """A small real WebP image (falls back to placeholder bytes without Pillow)."""
    try:
        import io
        from PIL import Image
    except ImportError:
        return f"fake-webp-{i}".encode()
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), ((37 * i) % 256, (91 * i) % 256, (53 * i) % 256)).save(buf, format="WEBP")
    return buf.getvalue()


def relpath(file_name: str) -> str:
    return f"{file_name[:4]}/{file_name[:5]}/{file_name}"


def build_fixture(root: Path, with_zips: bool = True, with_image_files: bool = True) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    meta_rows = []
    for a in ARTICLES:
        meta_rows.append({
            **{k: a.get(k) for k in ["pmcid", "year", "license", "title", "journal", "keywords", "mesh_terms", "authors"]},
            "doi": f"10.0/{a['pmcid']}", "pmid": a["pmcid"][3:], "link": f"https://pmc/{a['pmcid']}",
            "journal_detail": {"volume": "1", "issue": "2"}, "major_mesh_terms": a["mesh_terms"][:1],
        })
    pq.write_table(pa.table({"article_metadata": pa.array(meta_rows)}), root / "metadata.parquet")

    case_lists = [CASES[a["pmcid"]] for a in ARTICLES]
    pq.write_table(pa.table({"article_id": [a["pmcid"] for a in ARTICLES], "cases": pa.array(case_lists)}),
                   root / "cases.parquet")

    rows = []
    for i, (f, pid, gt, ml, itype, sub, subs, comp, _, caption) in enumerate(IMAGES):
        rows.append({
            "file_id": f"file_{i:07d}", "file": f, "main_image": f.rsplit("_", 3)[0], "image_component": comp,
            "patient_id": pid, "license": "CC BY", "file_size": 1234 + i, "caption": caption,
            "case_substring": str(subs), "image_type": itype, "image_subtype": sub,
            "radiology_region": "thorax" if itype == "radiology" else "", "radiology_region_granular": "",
            "radiology_view": "", "ml_labels_for_supervised_classification": str(ml),
            "gt_labels_for_semisupervised_classification": str(gt),
        })
    pd.DataFrame(rows).to_csv(root / "captions_and_labels.csv", index=False)
    pd.DataFrame({"file": ["captions_and_labels.csv"], "field": ["file"], "explanation": ["image name"]}).to_csv(
        root / "data_dictionary.csv", index=False)
    pq.write_table(pa.table({"file": [r["file"] for r in rows]}), root / "case_images.parquet")

    payload = {relpath(f): (_image_bytes(i), write) for i, (f, *_, write, _caption) in enumerate(IMAGES)}
    if with_image_files:
        for rel, (data, write) in payload.items():
            if write:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
    if with_zips:
        zdir = root / "_zips_src"
        zdir.mkdir(exist_ok=True)
        for i in range(1, 10):
            with zipfile.ZipFile(zdir / f"PMC{i}.zip", "w") as zf:
                for rel, (data, _) in payload.items():
                    if rel.startswith(f"PMC{i}/"):
                        zf.writestr(rel, data)
    return root
