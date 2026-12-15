"""Step 1: ingest MultiCaRe and select the pathology subset.

Reads the release files directly (no Zenodo calls), tags every image with a
pathology selection tier and its stain, joins images to cases and articles,
and returns tidy tables plus statistics for the data card.
"""
from __future__ import annotations

import ast
import json
import math
import random
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from . import multicare_schema as S
from .caption_labels import default_relabeler, relabel_captions


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def parse_list_cell(value) -> list[str]:
    """Turn a CSV cell holding a stringified list (or a real list) into list[str]."""
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None]
    if hasattr(value, "tolist"):  # numpy array from parquet
        return [str(v) for v in value.tolist() if v is not None]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "[]"}:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return [text]
    if isinstance(parsed, (list, tuple, set)):
        return [str(v) for v in parsed if v is not None]
    return [str(parsed)]


def image_relpath(file_name: str) -> str:
    """Relative path of an image inside the release: PMC1/PMC10/<file>."""
    return f"{file_name[:4]}/{file_name[:5]}/{file_name}"


def pmcid_of(case_or_patient_id: str) -> str:
    return str(case_or_patient_id).split("_")[0]


def most_specific_stains(labels) -> list[str]:
    """Stain labels present, dropping a parent when its child is also present."""
    present = [s for s in S.STAIN_CLASSES if s in set(labels)]
    parents = {S.STAIN_PARENT[s] for s in present if s in S.STAIN_PARENT}
    # walk up so 'immunofluorescence' also removes 'immunostaining'
    frontier = set(parents)
    while frontier:
        nxt = {S.STAIN_PARENT[p] for p in frontier if p in S.STAIN_PARENT}
        parents |= nxt
        frontier = nxt
    return [s for s in present if s not in parents]


def coarse_stains(stains) -> set[str]:
    return {S.STAIN_COARSE.get(s, s) for s in stains}


def _json_or_none(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if hasattr(value, "tolist"):
        value = value.tolist()
    return json.dumps(value, default=str, ensure_ascii=False)


def _str_list(value) -> list[str]:
    return parse_list_cell(value)


def _to_int_or_none(value):
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _check_files(root: Path) -> None:
    missing = [f for f in (S.METADATA_FILE, S.CASES_FILE, S.IMAGES_FILE) if not (root / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{root} is missing {', '.join(missing)}. Point --multicare-dir at the folder that "
            "holds metadata.parquet, cases.parquet and captions_and_labels.csv "
            "(multiversity calls it 'whole_multicare_dataset')."
        )


def load_articles(root: Path) -> pd.DataFrame:
    table = pq.read_table(root / S.METADATA_FILE)
    if "article_metadata" in table.column_names:
        rows = [r for r in table.column("article_metadata").to_pylist() if r]
    else:  # already flat
        rows = table.to_pylist()
    df = pd.DataFrame(rows)
    for col in S.ARTICLE_FIELDS:
        if col not in df.columns:
            df[col] = None
    df = df[S.ARTICLE_FIELDS].copy()
    df["pmcid"] = df["pmcid"].astype(str)
    df["year"] = df["year"].map(_to_int_or_none).astype("Int64")
    for col in ("keywords", "mesh_terms", "major_mesh_terms"):
        df[col] = df[col].map(_str_list)
    for col in ("authors", "journal_detail"):
        df[col] = df[col].map(_json_or_none)
    for col in ("doi", "pmid", "title", "journal", "link", "license"):
        df[col] = df[col].map(lambda v: None if v is None else str(v))
    return df.drop_duplicates("pmcid").reset_index(drop=True)


def load_cases(root: Path) -> pd.DataFrame:
    table = pq.read_table(root / S.CASES_FILE)
    if "cases" in table.column_names:
        rows = [c for case_list in table.column("cases").to_pylist() if case_list for c in case_list if c]
    else:
        rows = table.to_pylist()
    df = pd.DataFrame(rows)
    for col in S.CASE_FIELDS:
        if col not in df.columns:
            df[col] = None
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
    df = pd.read_csv(root / S.IMAGES_FILE, low_memory=False, dtype=str, keep_default_na=False, na_values=[""])
    missing = [c for c in S.REQUIRED_IMAGE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{S.IMAGES_FILE} lacks required columns {missing}. Found: {list(df.columns)}. "
            "The release format may have changed; check data_dictionary.csv."
        )
    for col in S.OPTIONAL_IMAGE_COLUMNS:
        if col not in df.columns:
            df[col] = None
    for col in S.LIST_COLUMNS:
        df[col] = df[col].map(parse_list_cell)
    df["file_size"] = pd.to_numeric(df["file_size"], errors="coerce").astype("Int64")
    df["patient_id"] = df["patient_id"].astype(str)
    df["file"] = df["file"].astype(str)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Per-image classification
# ---------------------------------------------------------------------------
def classify_image_row(gt_labels, ml_labels, image_type, image_subtype=None, raw_caption_labels=None) -> dict:
    """Pathology tier and stain resolution for one image.

    Caption evidence comes from the released caption labels when they hold an
    image type or stain; otherwise from the recovered raw caption labels (the
    release empties caption labels that conflict with ML labels).
    """
    gt, ml = set(gt_labels), set(ml_labels)
    rl = default_relabeler()

    released_types, released_stains = rl.types_and_stains(gt)
    released_stains = most_specific_stains(released_stains)
    raw = list(raw_caption_labels or [])
    raw_types, raw_stains = rl.types_and_stains(raw)
    raw_stains = most_specific_stains(raw_stains)

    if released_types or released_stains:
        evidence, cap_types, stain_caption = "released", released_types, released_stains
    elif raw_types or raw_stains:
        evidence, cap_types, stain_caption = "recovered", raw_types, raw_stains
    else:
        evidence, cap_types, stain_caption = "none", [], []
    implied = bool(stain_caption) and "pathology" not in [t for t in S.IMAGE_TYPES if t in gt] and evidence == "released"

    ml_pool = set(ml)
    if isinstance(image_subtype, str) and image_subtype:
        ml_pool.add(image_subtype)
    stain_ml = most_specific_stains(ml_pool)

    ml_type = image_type if isinstance(image_type, str) and image_type else None
    if ml_type is None:
        ml_types = [t for t in S.IMAGE_TYPES if t in ml]
        ml_type = ml_types[0] if ml_types else None

    cap_path = "pathology" in cap_types
    ml_path = ml_type == "pathology"
    other_cap_types = [t for t in cap_types if t != "pathology"]

    if cap_path and ml_path:
        tier = S.TIER_AGREE
    elif cap_path:
        tier = S.TIER_GT_ONLY
    elif ml_path and not cap_types:
        tier = S.TIER_ML_UNLABELLED
    elif ml_path:
        tier = S.TIER_ML_CONFLICT
    else:
        tier = None

    # Image type to trust downstream: caption labels were more accurate in the
    # MultiCaRe authors' review, so they win when present.
    if cap_path:
        resolved_type = "pathology"
    elif other_cap_types:
        resolved_type = other_cap_types[0]
    else:
        resolved_type = ml_type

    stain = stain_caption if stain_caption else stain_ml
    source = "caption" if stain_caption else ("ml" if stain_ml else "none")
    conflict = bool(stain_caption and stain_ml and not (coarse_stains(stain_caption) & coarse_stains(stain_ml)))
    primary = stain[0] if len(stain) == 1 else ("multiple" if stain else "unknown")

    return {
        "tier": tier,
        "caption_evidence": evidence,
        "caption_image_types": cap_types,
        "caption_mixed_types": cap_path and bool(other_cap_types),
        "released_caption_image_types": released_types,
        "caption_raw_labels": raw,
        "caption_raw_image_types": raw_types,
        "caption_raw_stains": raw_stains,
        "pathology_implied_by_stain": implied,
        "ml_image_type": ml_type,
        "resolved_image_type": resolved_type,
        "stains_caption": stain_caption,
        "stains_ml": stain_ml,
        "stains": stain,
        "stain_primary": primary,
        "stain_source": source,
        "stain_conflict": conflict,
    }


def classify_images(images: pd.DataFrame, recover_captions: bool = True, n_jobs: int = 1) -> pd.DataFrame:
    if recover_captions:
        raw = relabel_captions(images["caption"].tolist(), n_jobs=n_jobs)
    else:
        raw = [[] for _ in range(len(images))]
    rows = [
        classify_image_row(g, m, t, st, r)
        for g, m, t, st, r in zip(
            images["gt_labels_for_semisupervised_classification"],
            images["ml_labels_for_supervised_classification"],
            images["image_type"],
            images["image_subtype"],
            raw,
        )
    ]
    out = pd.concat([images.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    comp = out["image_component"]
    out["is_undivided"] = [
        (c == "undivided") if isinstance(c, str) and c else ("_undivided_" in f)
        for c, f in zip(comp, out["file"])
    ]
    wording = re.compile(S.STRONG_MICROSCOPY_PATTERN, re.IGNORECASE)
    out["caption_microscopy_wording"] = out["caption"].map(lambda c: bool(isinstance(c, str) and wording.search(c)))
    out["n_text_references"] = out["case_substring"].map(len)
    out["relpath"] = out["file"].map(image_relpath)
    out["case_id"] = out["patient_id"]
    out["pmcid"] = out["patient_id"].map(pmcid_of)
    return out


def caption_recovery_check(images: pd.DataFrame) -> dict:
    """How well the recovered caption labels reproduce the released ones.

    Compared on images whose released caption labels survived reconciliation.
    High agreement means the re-run labeller matches the authors' pipeline.
    """
    have = images[images["released_caption_image_types"].map(len) > 0]
    if not len(have):
        return {"images_compared": 0}
    rel = have["released_caption_image_types"].map(tuple)
    raw = have["caption_raw_image_types"].map(tuple)
    same = int((rel == raw).sum())
    raw_empty = int((raw.map(len) == 0).sum())
    out = {
        "images_compared": int(len(have)),
        "image_type_exact_match": same,
        "image_type_match_share": round(same / len(have), 4),
        "recovered_found_nothing": raw_empty,
        "recovered_differs": int(len(have) - same - raw_empty),
    }
    with_stain = have[have["caption_evidence"].eq("released") & have["stains_caption"].map(len).gt(0)]
    if len(with_stain):
        s_same = int((with_stain["stains_caption"].map(tuple) == with_stain["caption_raw_stains"].map(tuple)).sum())
        out.update({"stain_images_compared": int(len(with_stain)), "stain_exact_match": s_same,
                    "stain_match_share": round(s_same / len(with_stain), 4)})
    return out


def pathology_candidate_files(root: Path, n_jobs: int = 1) -> list[str]:
    """Relative paths of every image in any pathology tier (A to D).

    Used by the downloader to extract only pathology images from the PMC zips.
    All four tiers are kept so changing --keep-tiers later needs no re-download.
    """
    imgs = classify_images(load_images(root), n_jobs=n_jobs)
    return sorted(imgs.loc[imgs["tier"].notna(), "relpath"].tolist())


IMAGE_SCORE_COLUMNS = ["image_kind", "p_micrograph", "p_gross", "p_pathology"]


def decide_with_image(tier, image_kind, microscopy_wording, keep_gross: bool = True, rescue_b: bool = False):
    """Exclusion reason (None = keep) when an image check is available.

    A: kept if the image looks like pathology, or the caption has explicit microscopy wording.
    B: dropped (0 of 40 reviewed were micrographs), unless rescue_b and the image is a micrograph.
    C, D: kept only if the image looks like pathology.
    """
    if image_kind == "gross" and not keep_gross:
        return "gross_specimen"
    path_like = image_kind == "micrograph" or (image_kind == "gross" and keep_gross)
    if tier == S.TIER_AGREE:
        return None if (path_like or microscopy_wording) else f"image_check:{image_kind}"
    if tier == S.TIER_GT_ONLY:
        return None if (rescue_b and image_kind == "micrograph") else "caption_only_tier_B"
    return None if path_like else f"image_check:{image_kind}"


# ---------------------------------------------------------------------------
# Main selection
# ---------------------------------------------------------------------------
@dataclass
class SelectionResult:
    images: pd.DataFrame
    cases: pd.DataFrame
    articles: pd.DataFrame
    companion_images: pd.DataFrame
    excluded_images: pd.DataFrame
    stats: dict = field(default_factory=dict)


IMAGE_OUT_COLUMNS = [
    "file", "file_id", "relpath", "case_id", "pmcid", "tier", "caption",
    "stains", "stain_primary", "stain_source", "stains_caption", "stains_ml", "stain_conflict",
    "image_kind", "p_micrograph", "p_gross", "p_pathology", "caption_microscopy_wording",
    "caption_evidence", "caption_image_types", "caption_mixed_types", "caption_raw_labels",
    "ml_image_type", "resolved_image_type", "image_subtype", "pathology_implied_by_stain",
    "gt_labels_for_semisupervised_classification", "ml_labels_for_supervised_classification",
    "case_substring", "n_text_references", "is_undivided", "image_component", "main_image",
    "license", "file_size", "image_exists",
]
COMPANION_COLUMNS = [
    "file", "file_id", "relpath", "case_id", "pmcid", "resolved_image_type", "image_kind", "ml_image_type", "image_subtype",
    "tier", "caption_evidence", "caption_image_types", "caption", "gt_labels_for_semisupervised_classification",
    "ml_labels_for_supervised_classification", "case_substring", "is_undivided", "license",
]


def select_pathology(
    root: Path,
    keep_tiers: list[str] | None = None,
    pilot_articles: int | None = None,
    seed: int = 13,
    check_files: bool = True,
    require_image_files: bool = False,
    recover_captions: bool = True,
    n_jobs: int = 1,
    image_scores: pd.DataFrame | None = None,
    keep_gross: bool = True,
    rescue_b: bool = False,
) -> SelectionResult:
    """Select the pathology subset.

    Without image_scores, candidates are kept by tier (keep_tiers, default A and C).
    With image_scores (from scripts/01a_score_images.py), decide_with_image applies
    and keep_tiers is ignored.
    """
    root = Path(root)
    _check_files(root)
    keep_tiers = list(keep_tiers or S.DEFAULT_KEEP_TIERS)
    unknown = set(keep_tiers) - {S.TIER_AGREE, S.TIER_GT_ONLY, S.TIER_ML_UNLABELLED, S.TIER_ML_CONFLICT}
    if unknown:
        raise ValueError(f"Unknown tiers {sorted(unknown)}")

    articles = load_articles(root)
    cases = load_cases(root)
    images = classify_images(load_images(root), recover_captions=recover_captions, n_jobs=n_jobs)

    if check_files:
        images["image_exists"] = [(root / p).exists() for p in images["relpath"]]
    else:
        images["image_exists"] = pd.array([pd.NA] * len(images), dtype="boolean")

    if image_scores is not None:
        sc = image_scores.drop_duplicates("file").set_index("file")
        for col in IMAGE_SCORE_COLUMNS:
            images[col] = images["file"].map(sc[col]) if col in sc.columns else None
        images["image_kind"] = images["image_kind"].fillna("not_scored")
    else:
        images["image_kind"] = "not_checked"
        for col in IMAGE_SCORE_COLUMNS[1:]:
            images[col] = float("nan")

    stats: dict = {
        "source_dir": str(root.resolve()),
        "data_dictionary_present": (root / S.DATA_DICTIONARY_FILE).exists(),
        "keep_tiers": keep_tiers if image_scores is None else "rules with image check",
        "totals": {
            "articles": int(len(articles)),
            "cases": int(len(cases)),
            "images": int(len(images)),
            "image_types_ml": {k: int(v) for k, v in images["ml_image_type"].fillna("missing").value_counts().items()},
            "image_types_resolved": {k: int(v) for k, v in images["resolved_image_type"].fillna("missing").value_counts().items()},
        },
    }

    cand = images[images["tier"].notna()].copy()
    stats["candidates_by_tier"] = {k: int(v) for k, v in cand["tier"].value_counts().sort_index().items()}
    stats["candidates_by_tier_and_evidence"] = {
        f"{t} | {e}": int(n) for (t, e), n in cand.groupby(["tier", "caption_evidence"]).size().sort_index().items()
    }
    stats["caption_recovery"] = {
        "enabled": recover_captions,
        "images_with_emptied_caption_labels_recovered": int(images["caption_evidence"].eq("recovered").sum()),
        "check_against_released_labels": caption_recovery_check(images) if recover_captions else None,
    }

    # -- decide keep / exclude with a reason ---------------------------------
    case_ids = set(cases["case_id"])
    reasons = []
    for tier, cid, exists, kind, wording in zip(cand["tier"], cand["case_id"], cand["image_exists"],
                                                cand["image_kind"], cand["caption_microscopy_wording"]):
        if image_scores is not None:
            rule = decide_with_image(tier, kind, wording, keep_gross=keep_gross, rescue_b=rescue_b)
        elif tier not in keep_tiers:
            rule = "caption_names_other_image_type" if tier == S.TIER_ML_CONFLICT else f"tier_not_kept:{tier}"
        else:
            rule = None
        if rule:
            reasons.append(rule)
        elif cid not in case_ids:
            reasons.append("case_not_found")
        elif require_image_files and exists is not pd.NA and not bool(exists):
            reasons.append("image_file_missing")
        else:
            reasons.append(None)
    cand["exclusion_reason"] = reasons
    kept = cand[cand["exclusion_reason"].isna()].copy()
    excluded = cand[cand["exclusion_reason"].notna()].copy()
    stats["excluded_by_reason"] = {k: int(v) for k, v in excluded["exclusion_reason"].value_counts().items()}

    # gross specimens carry no stain; the ML stain guess on them is meaningless
    gross = kept["image_kind"].eq("gross")
    if gross.any():
        kept.loc[gross, "stains"] = pd.Series([[] for _ in range(int(gross.sum()))], index=kept.index[gross])
        kept.loc[gross, "stain_primary"] = "none"
        kept.loc[gross, "stain_source"] = "none"
        kept.loc[gross, "stain_conflict"] = False
    stats["image_check"] = {"enabled": image_scores is not None}
    if image_scores is not None:
        kind_by_tier = cand.groupby(["tier", "image_kind"]).size()
        stats["image_check"].update({
            "keep_gross": keep_gross,
            "rescue_b": rescue_b,
            "candidates_not_scored": int(cand["image_kind"].eq("not_scored").sum()),
            "kind_by_tier": {t: {k: int(n) for k, n in kind_by_tier[t].items()} for t in kind_by_tier.index.levels[0]
                             if t in kind_by_tier.index.get_level_values(0)},
            "tier_a_kept_by_wording_only": int((kept["tier"].eq(S.TIER_AGREE)
                                                & ~kept["image_kind"].isin(["micrograph", "gross"])).sum()),
        })

    # -- optional pilot sample (by article, so case series stay together) ---
    if pilot_articles:
        pmcids = sorted(kept["pmcid"].unique())
        rng = random.Random(seed)
        chosen = set(rng.sample(pmcids, min(pilot_articles, len(pmcids))))
        kept = kept[kept["pmcid"].isin(chosen)].copy()
        stats["pilot"] = {"articles_requested": pilot_articles, "articles_sampled": len(chosen), "seed": seed}

    # -- cases ----------------------------------------------------------------
    kept_case_ids = set(kept["case_id"])
    all_imgs_of_cases = images[images["case_id"].isin(kept_case_ids)]
    per_case = (
        kept.groupby("case_id")
        .agg(
            n_pathology_images=("file", "size"),
            n_pathology_images_text_referenced=("n_text_references", lambda s: int((s > 0).sum())),
            stains_present=("stains", lambda s: sorted({x for lst in s for x in lst})),
        )
        .reset_index()
    )
    per_case_all = (
        all_imgs_of_cases.groupby("case_id")
        .agg(
            n_images_total=("file", "size"),
            image_types_present=("resolved_image_type", lambda s: sorted({x for x in s if isinstance(x, str)})),
        )
        .reset_index()
    )
    path_cases = (
        cases[cases["case_id"].isin(kept_case_ids)]
        .merge(per_case, on="case_id", how="left")
        .merge(per_case_all, on="case_id", how="left")
    )
    path_cases["has_radiology_images"] = path_cases["image_types_present"].map(lambda t: "radiology" in t)
    path_cases = path_cases.merge(
        articles[["pmcid", "year", "journal", "license", "title", "doi", "link"]].rename(
            columns={"license": "article_license"}
        ),
        on="pmcid",
        how="left",
    )
    path_cases["article_found"] = path_cases["year"].notna() | path_cases["title"].notna()

    # -- articles, companion images -----------------------------------------
    path_articles = articles[articles["pmcid"].isin(set(path_cases["pmcid"]))].copy()
    kept_files = set(kept["file"])
    companions = images[images["case_id"].isin(kept_case_ids) & ~images["file"].isin(kept_files)].copy()

    # -- stats ----------------------------------------------------------------
    def counts(series):
        return {str(k): int(v) for k, v in series.value_counts().items()}

    stain_counter = Counter(s for lst in kept["stains"] for s in lst)
    years = path_cases.drop_duplicates("pmcid")["year"].dropna().astype(int)
    stats["kept"] = {
        "images": int(len(kept)),
        "cases": int(len(path_cases)),
        "articles": int(len(path_articles)),
        "images_by_tier": counts(kept["tier"]),
        "image_kind": counts(kept["image_kind"]),
        "caption_evidence": counts(kept["caption_evidence"]),
        "caption_mixed_types": int(kept["caption_mixed_types"].sum()),
        "stain_label_counts": dict(stain_counter.most_common()),
        "stain_primary": counts(kept["stain_primary"]),
        "stain_source": counts(kept["stain_source"]),
        "stain_conflicts": int(kept["stain_conflict"].sum()),
        "undivided_images": int(kept["is_undivided"].sum()),
        "images_with_text_reference": int((kept["n_text_references"] > 0).sum()),
        "image_files_found": None if not check_files else int(kept["image_exists"].sum()),
        "license_images": counts(kept["license"].fillna("missing")),
        "cases_with_radiology_images": int(path_cases["has_radiology_images"].sum()),
        "cases_without_text": int((path_cases["case_text"].str.len() == 0).sum()),
        "cases_missing_age": int(path_cases["age"].isna().sum()),
        "gender": counts(path_cases["gender"]),
        "articles_by_year_band": counts(
            pd.cut(years, bins=[1989, 2004, 2009, 2014, 2019, 2022, 2100],
                   labels=["1990-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2022", "2023+"]).astype(str)
        ) if len(years) else {},
        "articles_year_min": int(years.min()) if len(years) else None,
        "articles_year_max": int(years.max()) if len(years) else None,
        "companion_images": int(len(companions)),
        "companion_image_types": counts(companions["resolved_image_type"].fillna("missing")),
        "pathology_images_per_case_median": float(path_cases["n_pathology_images"].median()) if len(path_cases) else 0.0,
    }

    return SelectionResult(
        images=kept[IMAGE_OUT_COLUMNS].reset_index(drop=True),
        cases=path_cases.reset_index(drop=True),
        articles=path_articles.reset_index(drop=True),
        companion_images=companions[COMPANION_COLUMNS].reset_index(drop=True),
        excluded_images=excluded[IMAGE_OUT_COLUMNS + ["exclusion_reason"]].reset_index(drop=True),
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def write_outputs(result: SelectionResult, out_dir: Path, root: Path | None = None, copy_images: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pathology_images": out_dir / "pathology_images.parquet",
        "pathology_cases": out_dir / "pathology_cases.parquet",
        "pathology_articles": out_dir / "pathology_articles.parquet",
        "companion_images": out_dir / "companion_images.parquet",
        "excluded_images": out_dir / "excluded_images.parquet",
    }
    result.images.to_parquet(paths["pathology_images"], index=False)
    result.cases.to_parquet(paths["pathology_cases"], index=False)
    result.articles.to_parquet(paths["pathology_articles"], index=False)
    result.companion_images.to_parquet(paths["companion_images"], index=False)
    result.excluded_images.to_parquet(paths["excluded_images"], index=False)

    file_list = out_dir / "pathology_files.txt"
    file_list.write_text("\n".join(result.images["relpath"]) + "\n", encoding="utf-8")
    paths["pathology_files"] = file_list

    if copy_images:
        if root is None:
            raise ValueError("copy_images needs the MultiCaRe root")
        copied = 0
        for rel in result.images["relpath"]:
            src = Path(root) / rel
            if src.exists():
                dst = out_dir / "images" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1
        result.stats["kept"]["images_copied"] = copied

    stats_path = out_dir / "stats.json"
    stats_path.write_text(json.dumps(result.stats, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = out_dir / "ingest_report.md"
    report_path.write_text(render_report(result.stats), encoding="utf-8")
    paths.update({"stats": stats_path, "report": report_path})
    return {k: str(v) for k, v in paths.items()}


def _table(d: dict, k_head: str, v_head: str = "Count", total: int | None = None) -> str:
    if not d:
        return "_none_\n"
    lines = [f"| {k_head} | {v_head} |" + (" Share |" if total else ""), "| --- | ---: |" + (" ---: |" if total else "")]
    for k, v in d.items():
        share = f" {100 * v / total:.1f}% |" if total else ""
        lines.append(f"| {k} | {v:,} |{share}")
    return "\n".join(lines) + "\n"


def render_report(stats: dict) -> str:
    t, k = stats["totals"], stats["kept"]
    tier_notes = {
        S.TIER_AGREE: "caption and ML both say pathology",
        S.TIER_GT_ONLY: "caption says pathology, ML predicts another type",
        S.TIER_ML_UNLABELLED: "ML says pathology, caption names no image type",
        S.TIER_ML_CONFLICT: "ML says pathology, caption names another type (excluded by default)",
    }
    rec = stats.get("caption_recovery") or {}
    chk = rec.get("check_against_released_labels") or {}
    if rec.get("enabled"):
        stain_line = (
            f"Stain labels matched on {chk['stain_exact_match']:,} of {chk['stain_images_compared']:,} "
            f"({100 * chk['stain_match_share']:.1f}%).\n" if chk.get("stain_images_compared") else ""
        )
        recovery = (
            "## Caption labels recovered\n\n"
            "The release empties an image's caption labels whenever they conflict with its ML labels, so those "
            "images carry no caption evidence. Step 1 re-runs the authors' caption labeller (same 1,419 annotated "
            "n-grams and matching rules) to recover what the caption said.\n\n"
            f"Images whose emptied caption labels were recovered: "
            f"{rec['images_with_emptied_caption_labels_recovered']:,}\n\n"
            "**Fidelity check.** On images whose released caption labels survived, the recovered image type "
            f"matched exactly for {chk.get('image_type_exact_match', 0):,} of {chk.get('images_compared', 0):,} "
            f"({100 * chk.get('image_type_match_share', 0):.1f}%); the labeller found nothing for "
            f"{chk.get('recovered_found_nothing', 0):,} and a different type for {chk.get('recovered_differs', 0):,}.\n"
            f"{stain_line}\n"
            "Candidates by tier and where their caption evidence came from:\n\n"
            "| Tier | Caption evidence | Images |\n| --- | --- | ---: |\n"
            + "".join(
                f"| {key.split(' | ')[0]} | {key.split(' | ')[1]} | {n:,} |\n"
                for key, n in stats.get("candidates_by_tier_and_evidence", {}).items()
            )
        )
    else:
        recovery = "## Caption labels recovered\n\nCaption recovery was switched off (--no-caption-recovery).\n"
    ic = stats.get("image_check") or {}
    if ic.get("enabled"):
        rules_line = (
            "Selection rules (image check): tier A kept if the image looks like a micrograph"
            + (" or gross specimen" if ic.get("keep_gross") else "")
            + ", or its caption has explicit microscopy wording; tier B dropped"
            + (" unless the image is a micrograph" if ic.get("rescue_b") else "")
            + "; tiers C and D kept only if the image looks like pathology."
        )
        kinds = sorted({k for d in ic["kind_by_tier"].values() for k in d})
        head = "| Tier | " + " | ".join(kinds) + " |\n| --- |" + " ---: |" * len(kinds) + "\n"
        rows = "".join(
            f"| {t} | " + " | ".join(f"{d.get(k, 0):,}" for k in kinds) + " |\n" for t, d in ic["kind_by_tier"].items()
        )
        image_section = (
            "## Image check\n\nEach candidate image was matched by BiomedCLIP to the closest of eight image kinds "
            "(scripts/01a_score_images.py).\n\n"
            f"Candidates without a score: {ic['candidates_not_scored']:,}. Tier A images kept on caption wording "
            f"alone (image not judged pathology): {ic['tier_a_kept_by_wording_only']:,}.\n\n"
            "Image kind by tier (all candidates):\n\n" + head + rows
        )
    else:
        kt = stats["keep_tiers"]
        rules_line = "Kept tiers: " + (", ".join(kt) if isinstance(kt, list) else str(kt))
        image_section = ""
    tiers = "\n".join(
        f"| {tier} | {n:,} | {tier_notes.get(tier, '')} |" for tier, n in stats["candidates_by_tier"].items()
    )
    files_line = (
        "not checked (--no-check-files)" if k["image_files_found"] is None
        else f"{k['image_files_found']:,} of {k['images']:,} found on disk"
    )
    pilot = stats.get("pilot")
    pilot_line = (
        f"\n**Pilot sample:** {pilot['articles_sampled']:,} articles (seed {pilot['seed']}).\n" if pilot else ""
    )
    return f"""# Step 1 data card: MultiCaRe pathology subset

Source: `{stats['source_dir']}` (data_dictionary.csv present: {stats['data_dictionary_present']})
{pilot_line}
## Totals in the release

| Item | Count |
| --- | ---: |
| Articles | {t['articles']:,} |
| Cases | {t['cases']:,} |
| Images | {t['images']:,} |

ML image type across all images:

{_table(t['image_types_ml'], 'ML image_type', total=t['images'])}
## Pathology candidates by tier

| Tier | Images | Meaning |
| --- | ---: | --- |
{tiers}

{rules_line}

{recovery}
{image_section}

Excluded images by reason:

{_table(stats['excluded_by_reason'], 'Reason')}
## Kept subset

| Item | Count |
| --- | ---: |
| Pathology images | {k['images']:,} |
| Cases | {k['cases']:,} |
| Articles | {k['articles']:,} |
| Median pathology images per case | {k['pathology_images_per_case_median']:.1f} |
| Images referenced in case text | {k['images_with_text_reference']:,} |
| Undivided (not split from a compound figure) | {k['undivided_images']:,} |
| Caption vs ML stain conflicts | {k['stain_conflicts']:,} |
| Caption names pathology and another type | {k['caption_mixed_types']:,} |
| Gross specimens (kept as image kind 'gross', no stain) | {k['image_kind'].get('gross', 0):,} |
| Cases that also have radiology images | {k['cases_with_radiology_images']:,} |
| Companion (non-pathology) images of these cases | {k['companion_images']:,} |
| Cases with empty text | {k['cases_without_text']:,} |
| Cases missing age | {k['cases_missing_age']:,} |

Image files: {files_line}. Article years: {k['articles_year_min']} to {k['articles_year_max']}.

### Stains

Primary stain per image (an image with two stain labels counts as `multiple`):

{_table(k['stain_primary'], 'Stain', total=k['images'] or None)}
Where the stain label came from:

{_table(k['stain_source'], 'Source', total=k['images'] or None)}
### Patients and articles

{_table(k['gender'], 'Gender', total=k['cases'] or None)}
{_table(k['articles_by_year_band'], 'Article years', total=k['articles'] or None)}
### Licences (per image)

{_table(k['license_images'], 'Licence', total=k['images'] or None)}
### Companion image types

Non-pathology images of the kept cases, by resolved image type (caption label first, ML label otherwise):

{_table(k['companion_image_types'], 'Image type')}"""
