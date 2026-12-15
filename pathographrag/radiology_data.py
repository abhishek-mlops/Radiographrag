"""Load MultiCaRe tables and recover image-modality labels for radiology cases."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from . import multicare_schema as S
from .caption_labels import default_relabeler, relabel_captions


def parse_list_cell(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None]
    if hasattr(value, "tolist"):
        return [str(item) for item in value.tolist() if item is not None]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "[]"}:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    if isinstance(parsed, (list, tuple, set)):
        return [str(item) for item in parsed if item is not None]
    return [str(parsed)]


def _to_int_or_none(value):
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def image_relpath(file_name: str) -> str:
    return f"{file_name[:4]}/{file_name[:5]}/{file_name}"


def pmcid_of(case_id: str) -> str:
    return str(case_id).split("_")[0]


def load_articles(root: Path) -> pd.DataFrame:
    root = Path(root)
    table = pq.read_table(root / S.METADATA_FILE)
    if "article_metadata" in table.column_names:
        rows = [row for row in table.column("article_metadata").to_pylist() if row]
    else:
        rows = table.to_pylist()
    df = pd.DataFrame(rows)
    for column in S.ARTICLE_FIELDS:
        if column not in df:
            df[column] = None
    df = df[S.ARTICLE_FIELDS].copy()
    df["pmcid"] = df["pmcid"].astype(str)
    df["year"] = df["year"].map(_to_int_or_none).astype("Int64")
    for column in ("keywords", "mesh_terms", "major_mesh_terms"):
        df[column] = df[column].map(parse_list_cell)
    for column in ("authors", "journal_detail"):
        df[column] = df[column].map(lambda value: None if value is None else str(value))
    for column in ("doi", "pmid", "title", "journal", "link", "license"):
        df[column] = df[column].map(lambda value: None if value is None else str(value))
    return df.drop_duplicates("pmcid").reset_index(drop=True)


def load_cases(root: Path) -> pd.DataFrame:
    table = pq.read_table(Path(root) / S.CASES_FILE)
    if "cases" in table.column_names:
        rows = [case for group in table.column("cases").to_pylist() if group for case in group if case]
    else:
        rows = table.to_pylist()
    df = pd.DataFrame(rows)
    for column in S.CASE_FIELDS:
        if column not in df:
            df[column] = None
    df = df[S.CASE_FIELDS].copy()
    df["case_id"] = df["case_id"].astype(str)
    df["pmcid"] = df["case_id"].map(pmcid_of)
    df["age"] = df["age"].map(_to_int_or_none).astype("Int64")
    df["gender"] = df["gender"].fillna("Unknown").astype(str)
    df["case_text"] = df["case_text"].fillna("").astype(str)
    return df.drop_duplicates("case_id").reset_index(drop=True)[
        ["case_id", "pmcid", "age", "gender", "case_text"]
    ]


def load_images(root: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(root) / S.IMAGES_FILE, low_memory=False, dtype=str,
                     keep_default_na=False, na_values=[""])
    missing = [column for column in S.REQUIRED_IMAGE_COLUMNS if column not in df]
    if missing:
        raise ValueError(f"{S.IMAGES_FILE} lacks required columns {missing}; found {list(df.columns)}")
    for column in S.OPTIONAL_IMAGE_COLUMNS:
        if column not in df:
            df[column] = None
    for column in S.LIST_COLUMNS:
        df[column] = df[column].map(parse_list_cell)
    df["file_size"] = pd.to_numeric(df["file_size"], errors="coerce").astype("Int64")
    df["patient_id"] = df["patient_id"].astype(str)
    df["file"] = df["file"].astype(str)
    return df.reset_index(drop=True)


def classify_images(images: pd.DataFrame, recover_captions: bool = True, n_jobs: int = 1) -> pd.DataFrame:
    """Resolve caption and release modality labels for radiology cases and their companions."""
    captions = images["caption"].tolist()
    raw_labels = relabel_captions(captions, n_jobs=n_jobs) if recover_captions else [[] for _ in captions]
    relabeler = default_relabeler()
    rows = []
    for released, ml, image_type, raw in zip(
        images["gt_labels_for_semisupervised_classification"],
        images["ml_labels_for_supervised_classification"],
        images["image_type"],
        raw_labels,
    ):
        released_types, _ = relabeler.types_and_stains(released)
        raw_types, _ = relabeler.types_and_stains(raw)
        if released_types:
            evidence, caption_types = "released", released_types
        elif raw_types:
            evidence, caption_types = "recovered", raw_types
        else:
            evidence, caption_types = "none", []
        ml_type = image_type if isinstance(image_type, str) and image_type else None
        if ml_type is None:
            ml_types = [kind for kind in S.IMAGE_TYPES if kind in set(ml)]
            ml_type = ml_types[0] if ml_types else None
        rows.append({
            "caption_evidence": evidence,
            "caption_image_types": caption_types,
            "released_caption_image_types": released_types,
            "caption_raw_labels": raw,
            "caption_raw_image_types": raw_types,
            "ml_image_type": ml_type,
            "resolved_image_type": caption_types[0] if caption_types else ml_type,
        })
    out = pd.concat([images.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    components = out["image_component"]
    out["is_undivided"] = [
        (component == "undivided") if isinstance(component, str) and component else ("_undivided_" in file_name)
        for component, file_name in zip(components, out["file"])
    ]
    out["n_text_references"] = out["case_substring"].map(len)
    out["relpath"] = out["file"].map(image_relpath)
    out["case_id"] = out["patient_id"]
    out["pmcid"] = out["patient_id"].map(pmcid_of)
    return out
