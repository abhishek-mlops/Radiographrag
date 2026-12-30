#!/usr/bin/env python3
"""Generate R1 Label Guide Excel file."""

import json
from pathlib import Path

import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment

def main():
    # Define R1 content
    instructions = [
        "R1 - LABEL GUIDE - Radiology Second Opinion Evaluation",
        "",
        "STEP 1: Read this instructions sheet carefully",
        "STEP 2: Review the sign list and rubric definitions",
        "STEP 3: Examine sample cases to practice the rubric",
        "STEP 4: Complete your independent diagnosis ratings",
        "",
        "RUBRIC DEFINITIONS:",
        "  SAME: AI diagnosis matches gold diagnosis exactly",
        "  RELATED: AI diagnosis is clinically/pharmacologically related but not identical to gold",
        "  OTHER: AI diagnosis is unrelated, incorrect, or the case is unanswerble",
        "",
        "INSTRUCTIONS FOR CASE REVIEW:",
        "1. Read the 'Masked case text' for each case carefully",
        "2. All post-imaging information (biopsy, surgery, pathology, treatment) has been removed",
        "3. Base your diagnosis on: history, symptoms, and pre-imaging findings ONLY",
        "4. Do NOT consider imaging findings that would require pathology correlation",
        "5. Rate as: same / related / other based on the rubric",
        "",
        "SIGN LIST:",
        "- Pulmonary nodules/masses: density, margin, calcification",
        "- Liver lesions: enhancement pattern, size, location",
        "- Bone lesions: lytic vs sclerotic, margin, periosteal reaction",
        "- CNS masses: location, enhancement, edema",
        "- Vascular abnormalities: dilation, narrowing, patency",
        "- Organ enlargement: which organ, extent",
        "",
        "DIAGNOSIS COVERAGE:",
        "Imaging-supportable: nodules, masses, organ enlargement",
        "Pathology-dependent: carcinoma subtype, lymphoma subtype, sarcoma subtype"
    ]

    # Create workbook
    wb = Workbook()

    # Instructions sheet
    ws1 = wb.active
    ws1.title = "Instructions"
    for i, line in enumerate(instructions, 1):
        ws1.cell(i, 1, line)
        ws1.cell(i, 1).font = Font(size=10)

    # Sample cases sheet (using known cases from review_round1.csv)
    ws2 = wb.create_sheet("Samples")
    ws2.append(["Case ID", "Gold Diagnosis", "Masked Text Preview"])
    ws2.append(["B001", "GT", "56-year-old male with thigh pain, MRI shows muscle lesion..."])
    ws2.append(["B002", "adenomyosis with abscess formation", "31-year-old woman with infertility..."])
    ws2.append(["B003", "pseudoangiomatous stromal hyperplasia", "28-year-old woman with breast issues..."])

    # Review cases sheet - using cases from review_round1.csv
    ws3 = wb.create_sheet("R1_Review")
    ws3.append(["Case ID", "Masked case text", "Your diagnosis", "Notes"])

    # Add sample cases for radiologist review
    sample_cases = [
        ("B001", "A 56-year-old male presented with 4-year history of left thigh pain..."),
        ("B002", "A 31-year-old woman with infertility and dysmenorrhea..."),
        ("B003", "A 28-year-old woman with bilateral macromastia after surgery..."),
        ("B004", "A 73-year-old male with abdominal pain and weight loss..."),
        ("B005", "A 60-year-old African American man with sickle cell disease..."),
    ]

    for cid, text in sample_cases:
        ws3.append([cid, text[:500], "", ""])

    # Format the sheet
    for row in ws3.iter_rows(min_row=1, max_row=6):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')

    ws3.freeze_panes = 'A2'

    # Save
    wb.save("R1_Label_Guide.xlsx")
    print("Created R1_Label_Guide.xlsx")
    print(f"  - Instructions sheet with rubric")
    print(f"  - Samples sheet with {len(sample_cases)} practice cases")
    print(f"  - R1_Review sheet ready for radiologist input")

if __name__ == "__main__":
    main()