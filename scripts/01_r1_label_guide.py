#!/usr/bin/env python3
"""
R1: Label Guide for Radiology GraphRAG

This script prepares the Label Guide sheets that radiologists review
to establish the rubric for evaluating AI responses in later phases.

According to the Framework (section 6):
- 2 radiologists, 30-50 cases
- Review sign list, "same/related/other" rubric
- Decide which diagnoses imaging can support

Usage:
    python scripts/01_r1_label_guide.py --split dev
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def load_cases(split: str = "dev", limit: int = 50):
    """Load cases from the split for R1 review."""
    case_split = pd.read_parquet("data/interim/02_radiology_split_clean/case_split.parquet")
    selected = case_split[case_split["split"] == split].head(limit)
    return selected["case_id"].tolist()


def load_case_details(case_id: str):
    """Load detailed case information from benchmark files."""
    for file_path in [
        Path("data/benchmark_v1/benchmark_test.jsonl"),
        Path("data/benchmark_v1/benchmark_dev.jsonl"),
    ]:
        if file_path.exists():
            with open(file_path) as f:
                for line in f:
                    d = json.loads(line)
                    if d.get("case_id") == case_id:
                        return d
    return None


def create_r1_evaluation_sheet(output_path: str = "R1_Label_Guide.xlsx"):
    """Create the R1 Label Guide Excel file for radiologist review."""

    # Load cases for review
    case_ids = load_cases("dev", limit=50)

    # Build sign/rubric definitions
    rubric = {
        "same": "AI diagnosis matches gold diagnosis exactly",
        "related": "AI diagnosis is clinically/pharmacologically related but not identical to gold",
        "other": "AI diagnosis is unrelated, incorrect, or the case is unanswerble"
    }

    # Load diagnosis coverage info
    coverage_info = """
Diagnosis Coverage for R1 Review:

Imaging-supportable diagnoses (can be diagnosed from imaging alone):
- Pulmonary nodules/masses
- Liver lesions
- Bone lesions
- CNS masses
- Vascular abnormalities
- Organ enlargement

Pathology-dependent diagnoses (require biopsy/surgery/histology):
- Most sarcomas
- Most lymphomas (subtypes)
- Most carcinomas (histological subtype)
- Benign vs malignant determination
- Genetic mutations/variants

Important Note: Radiology reports should focus on IMAGING FINDINGS only.
Post-imaging information (biopsy, surgery, pathology, treatment) must be masked.
"""

    # Create Excel with instructions
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

        # Sheet 1: Instructions
        instructions = [
            "R1 - LABEL GUIDE - Radiology Second Opinion Evaluation",
            "",
            "STEP 1: Read this instructions sheet carefully",
            "STEP 2: Review the sign list and rubric definitions",
            "STEP 3: Examine sample cases to practice the rubric",
            "STEP 4: Complete your independent diagnosis ratings",
            "",
            "INSTRUCTIONS FOR CASE REVIEW:",
            "1. Read the 'Masked case text' for each case carefully",
            "2. All post-imaging information (biopsy, surgery, pathology, treatment) has been removed",
            "3. Base your diagnosis on: history, symptoms, and pre-imaging findings ONLY",
            "4. Do NOT consider imaging findings that would require pathology correlation",
            "5. Rate as: same / related / other based on the rubric",
            "",
            "RUBRIC DEFINITIONS:",
        ]

        for label, desc in rubric.items():
            instructions.append(f"  {label.upper()}: {desc}")

        instructions.append(coverage_info)

        pd.DataFrame({"Instructions": instructions}).to_excel(
            writer, sheet_name="Instructions", index=False
        )

        # Sheet 2: Sample Cases (first 5 for practice)
        sample_cases = []
        for case_id in case_ids[:5]:
            case = load_case_details(case_id)
            if case:
                gold_diag = case.get("gold", {}).get("final_diagnosis", "Unknown")
                sentences = case.get("query", {}).get("sentences", [])
                text = " ".join(s.get("text", "") for s in sentences)
                sample_cases.append({
                    "Case ID": case_id,
                    "Gold Diagnosis": gold_diag,
                    "Masked Text (first 500 chars)": text[:500] + "..." if len(text) > 500 else text
                })

        if sample_cases:
            pd.DataFrame(sample_cases).to_excel(
                writer, sheet_name="Samples", index=False
            )

        # Sheet 3: Review Cases (for actual R1 work)
        review_cases = []
        for case_id in case_ids:
            case = load_case_details(case_id)
            if case:
                gold_diag = case.get("gold", {}).get("final_diagnosis", "")
                sentences = case.get("query", {}).get("sentences", [])
                text = " ".join(s.get("text", "") for s in sentences)

                review_cases.append({
                    "Case ID": case_id,
                    "Masked case text": text,
                    "Your diagnosis (before seeing AI)": "",
                    "Notes": ""
                })

        pd.DataFrame(review_cases).to_excel(
            writer, sheet_name="R1_Review", index=False
        )

    print(f"Created R1 Label Guide: {output_path}")
    print(f"Total cases for review: {len(review_cases)}")