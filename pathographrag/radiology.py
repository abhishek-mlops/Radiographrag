"""Radiology-first selection of MultiCaRe cases and their associated evidence."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .radiology_data import classify_images, load_articles, load_cases, load_images


@dataclass
class RadiologySelection:
    cases: pd.DataFrame
    articles: pd.DataFrame
    radiology_images: pd.DataFrame
    case_images: pd.DataFrame
    ancillary_images: pd.DataFrame
    conflicts: pd.DataFrame
    stats: dict = field(default_factory=dict)


def select_radiology(
    root: Path,
    pilot_articles: int | None = None,
    seed: int = 13,
    check_files: bool = True,
    recover_captions: bool = True,
    n_jobs: int = 1,
) -> RadiologySelection:
    """Keep cases with a radiology image, retaining all same-case images and text.

    An image is a radiology candidate when any released modality signal identifies
    it as radiology. Conflicting signals are retained and reported for review.
    """
    root = Path(root)
    articles = load_articles(root)
    cases = load_cases(root)
    images = classify_images(load_images(root), recover_captions=recover_captions, n_jobs=n_jobs)

    label_sources = []
    for row in images.itertuples(index=False):
        source = []
        if str(row.image_type).strip().lower() == "radiology":
            source.append("image_type")
        if "radiology" in set(row.ml_labels_for_supervised_classification or []):
            source.append("ml_labels")
        if "radiology" in set(row.gt_labels_for_semisupervised_classification or []):
            source.append("caption_labels")
        if "radiology" in set(row.caption_image_types or []):
            source.append("caption_recovery")
        label_sources.append(source)
    images["radiology_label_sources"] = label_sources
    images["is_radiology_candidate"] = images["radiology_label_sources"].map(
        lambda sources: any(source != "caption_recovery" for source in sources)
    )
    caption_only_hints = int(
        images["radiology_label_sources"].map(lambda sources: sources == ["caption_recovery"]).sum()
    )

    candidate_ids = set(images.loc[images["is_radiology_candidate"], "case_id"])
    case_ids = candidate_ids & set(cases["case_id"])
    if not case_ids:
        raise ValueError("No cases with radiology images were found in the release.")

    radiology_case_ids = set(case_ids)
    primary_radiology = images["image_type"].astype(str).str.strip().str.lower().eq("radiology")
    ml_radiology = images["ml_labels_for_supervised_classification"].map(
        lambda labels: "radiology" in set(labels)
    )
    images["radiology_primary_ml_agree"] = primary_radiology & ml_radiology
    images["radiology_modality"] = images["resolved_image_type"]
    images.loc[images["is_radiology_candidate"] & images["radiology_primary_ml_agree"],
               "radiology_modality"] = "radiology"
    images.loc[images["is_radiology_candidate"] & ~images["radiology_primary_ml_agree"],
               "radiology_modality"] = "unverified_radiology_candidate"
    images["radiology_caption_hint_only"] = (
        ~images["is_radiology_candidate"]
        & images["caption_image_types"].map(lambda types: "radiology" in types)
    )
    images.loc[images["radiology_caption_hint_only"], "radiology_modality"] = "unverified_radiology_caption_hint"
    images["caption_modality_disagreement"] = (
        images["is_radiology_candidate"]
        & images["caption_image_types"].map(
            lambda types: any(image_type != "radiology" for image_type in types)
        )
    )
    images["caption_disagreement_types"] = images["caption_image_types"].map(
        lambda types: [value for value in types if value != "radiology"] if isinstance(types, list) else []
    )
    images["image_kind"] = images["radiology_modality"]
    radiology_images = images[
        images["is_radiology_candidate"] & images["case_id"].isin(radiology_case_ids)
    ].copy()
    case_images = images[images["case_id"].isin(radiology_case_ids)].copy()

    if check_files:
        case_images["image_exists"] = [(root / rel).is_file() for rel in case_images["relpath"]]
    else:
        case_images["image_exists"] = pd.array([pd.NA] * len(case_images), dtype="boolean")

    case_counts = case_images.groupby("case_id").agg(
        n_images=("file", "size"),
        image_types_present=("radiology_modality", lambda col: sorted({v for v in col if isinstance(v, str)})),
    )
    cases = cases[cases["case_id"].isin(radiology_case_ids)].merge(case_counts, on="case_id", how="left")
    cases["has_radiology_images"] = True
    cases = cases.merge(
        articles[["pmcid", "year", "journal", "license", "title", "doi", "link"]].rename(
            columns={"license": "article_license"}
        ),
        on="pmcid",
        how="left",
    )
    selected_articles = articles[articles["pmcid"].isin(set(cases["pmcid"]))].copy()

    if pilot_articles:
        pmcids = sorted(selected_articles["pmcid"].unique())
        chosen = set(random.Random(seed).sample(pmcids, min(pilot_articles, len(pmcids))))
        cases = cases[cases["pmcid"].isin(chosen)].copy()
        selected_articles = selected_articles[selected_articles["pmcid"].isin(chosen)].copy()
        case_ids = set(cases["case_id"])
        case_images = case_images[case_images["case_id"].isin(case_ids)].copy()
        radiology_images = radiology_images[radiology_images["case_id"].isin(case_ids)].copy()

    ancillary_images = case_images[~case_images["is_radiology_candidate"]].copy()
    conflicting = case_images[
        case_images["caption_modality_disagreement"]
    ][[
        "file", "case_id", "pmcid", "image_type", "ml_image_type", "radiology_primary_ml_agree",
        "radiology_modality", "resolved_image_type",
        "radiology_label_sources", "caption_image_types", "caption_disagreement_types", "caption",
    ]].copy()
    stats = {
        "source_dir": str(root.resolve()),
        "articles": int(len(selected_articles)),
        "cases": int(len(cases)),
        "radiology_images": int(len(radiology_images)),
        "all_case_images": int(len(case_images)),
        "ancillary_images": int(len(ancillary_images)),
        "case_image_types": {
            str(k): int(v) for k, v in case_images["radiology_modality"].fillna("unknown").value_counts().items()
        },
        "radiology_label_sources": {
            str(k): int(v) for k, v in radiology_images["radiology_label_sources"].map(
                lambda values: "+".join(values)
            ).value_counts().items()
        },
        "radiology_candidates_without_primary_ml_agreement": int(
            (case_images["is_radiology_candidate"] & ~case_images["radiology_primary_ml_agree"]).sum()
        ),
        "radiology_candidates_with_caption_modality_disagreement": int(len(conflicting)),
        "caption_disagreements_with_primary_ml_agreement": int((
            conflicting["image_type"].eq("radiology") & conflicting["ml_image_type"].eq("radiology")
        ).sum()),
        "caption_disagreements_without_primary_ml_agreement": int((
            ~conflicting["image_type"].eq("radiology") | ~conflicting["ml_image_type"].eq("radiology")
        ).sum()),
        "caption_disagreement_types": {
            str(kind): int(count) for kind, count in
            pd.Series([v for values in conflicting["caption_disagreement_types"] for v in values]).value_counts().items()
        },
        "caption_only_radiology_hints_excluded": caption_only_hints,
        "caption_only_radiology_hints_in_selected_cases": int(case_images["radiology_caption_hint_only"].sum()),
        "case_image_files_found": int(case_images["image_exists"].fillna(False).sum()) if check_files else None,
        "radiology_image_files_found": int(case_images.loc[
            case_images["is_radiology_candidate"], "image_exists"
        ].fillna(False).sum()) if check_files else None,
        "cases_without_text": int(cases["case_text"].str.strip().eq("").sum()),
        "years": {
            "min": int(cases["year"].dropna().min()) if cases["year"].notna().any() else None,
            "max": int(cases["year"].dropna().max()) if cases["year"].notna().any() else None,
        },
        "caption_recovery": recover_captions,
    }
    if pilot_articles:
        stats["pilot"] = {"articles_requested": pilot_articles, "articles_sampled": len(selected_articles), "seed": seed}

    return RadiologySelection(
        cases=cases.reset_index(drop=True),
        articles=selected_articles.reset_index(drop=True),
        radiology_images=radiology_images.reset_index(drop=True),
        case_images=case_images.reset_index(drop=True),
        ancillary_images=ancillary_images.reset_index(drop=True),
        conflicts=conflicting.reset_index(drop=True),
        stats=stats,
    )


def write_radiology_outputs(result: RadiologySelection, out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "radiology_cases": result.cases,
        "radiology_articles": result.articles,
        "radiology_images": result.radiology_images,
        "case_images": result.case_images,
        "ancillary_images": result.ancillary_images,
        "radiology_conflicts": result.conflicts,
    }
    paths = {}
    for name, table in tables.items():
        paths[name] = out_dir / f"{name}.parquet"
        table.to_parquet(paths[name], index=False)
    paths["stats"] = out_dir / "stats.json"
    paths["stats"].write_text(json.dumps(result.stats, indent=2, default=str), encoding="utf-8")
    paths["report"] = out_dir / "radiology_selection_report.md"
    stats = result.stats
    lines = [
        "# Radiology case selection",
        "",
        "A case is selected when at least one official modality field or released modality label identifies "
        "a radiology image. Caption-text-only hints do not determine inclusion. Images are resolved as radiology "
        "when the released image_type and ML label agree; other candidates are marked unverified. Caption labels "
        "that mention other image types are retained for audit rather than overriding those fields. All images "
        "and the complete case text for selected cases are retained.",
        "",
        "| Item | Count |",
        "| --- | ---: |",
        f"| Articles | {stats['articles']:,} |",
        f"| Cases with radiology images | {stats['cases']:,} |",
        f"| Radiology image candidates | {stats['radiology_images']:,} |",
        f"| Candidates without image_type/ML agreement | "
        f"{stats['radiology_candidates_without_primary_ml_agreement']:,} |",
        f"| All images belonging to selected cases | {stats['all_case_images']:,} |",
        f"| Companion image records not selected as radiology | {stats['ancillary_images']:,} |",
        f"| Image files present for selected cases | "
        f"{stats['case_image_files_found']:,} / {stats['all_case_images']:,} |",
        f"| Radiology candidates with other modality types in their captions | "
        f"{stats['radiology_candidates_with_caption_modality_disagreement']:,} |",
        f"| Of those, image_type and ML both confirm radiology | "
        f"{stats['caption_disagreements_with_primary_ml_agreement']:,} |",
        f"| Of those, primary/ML labels still disagree | "
        f"{stats['caption_disagreements_without_primary_ml_agreement']:,} |",
        f"| Caption-only radiology hints among selected cases (unverified) | "
        f"{stats['caption_only_radiology_hints_in_selected_cases']:,} |",
        f"| Caption-only radiology hints excluded from selection | {stats['caption_only_radiology_hints_excluded']:,} |",
        f"| Cases without text | {stats['cases_without_text']:,} |",
        "",
        "## Radiology label sources",
        "",
    ]
    lines.extend(f"- `{name}`: {count:,}" for name, count in stats["radiology_label_sources"].items())
    lines += ["", "## Caption disagreement types (not exclusive)", ""]
    lines.extend(f"- `{name}`: {count:,}" for name, count in stats["caption_disagreement_types"].items())
    lines += ["", "## Resolved modalities across selected cases", ""]
    lines.extend(f"- `{name}`: {count:,}" for name, count in stats["case_image_types"].items())
    lines += ["", "## Files", ""]
    lines.extend(f"- `{name}.parquet`: {len(table):,} rows" for name, table in tables.items())
    paths["report"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths
