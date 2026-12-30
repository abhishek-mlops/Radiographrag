"""Structured, evidence-quoted extraction for radiology case reports."""
from __future__ import annotations

import re

import pandas as pd

from .evidence import quote_match

NULLABLE_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}
EVIDENCE = {
    "type": "object",
    "properties": {"evidence_id": {"type": "string"}, "quote": {"type": "string"}},
    "required": ["evidence_id", "quote"],
    "additionalProperties": False,
}

RADIOLOGY_SYSTEM = """You extract structured facts from a published medical case report.
Use only the supplied numbered case sentences [S1], [S2], ... and image captions [C1], [C2], ...
Do not infer facts from medical knowledge. Use null or "unknown" when a field is not stated.

Extract:
- final_diagnosis: the final diagnosis reported for this case, not a differential.
- diagnosis_evidence: every source line that explicitly supports or names that final diagnosis.
- differential_diagnoses: other diagnoses explicitly considered, suspected, or ruled out.
- imaging_findings: findings explicitly stated for CT, MRI, X-ray, ultrasound, PET, or other imaging.
  Give one finding per item. Keep modality, anatomy, laterality, polarity, size and quote.
  sign: ALWAYS fill it. It is the property or structure observed, e.g. signal, enhancement,
  density, echogenicity, mass, effusion.
  value: how the sign is described, e.g. hyperintense, heterogeneous, 3 cm lesion; else null.
  Example: "T2 hyperintense lesion" gives sequence_or_phase T2, sign signal, value hyperintense.
  certainty: definite, probable or possible, going by the wording of the report.
  time: "at" for imaging done to work up this presentation before the diagnosis was confirmed;
  "before" for older imaging from past history; "after" for follow-up once diagnosed or treated;
  "unknown" only if the text does not allow you to tell.
- other_evidence: relevant non-imaging evidence stated in the case.
  Keep the department, time, text, and source quote.
  department must be exactly one of: pathology, laboratory, surgery, clinical, ecg, endoscopy, treatment, other. Use other for anything else.

Further rules:
- The time definitions apply to other_evidence too. Pathology from a biopsy or surgery
  done after the diagnostic imaging is "after".
- Ultrasound and echocardiography results are imaging_findings, never other_evidence.
- Extract each finding separately, including every one listed in the same sentence.
- certainty: "possible" for suspected, suggested, may or likely wording; "probable" for
  consistent with or most likely; "definite" only for findings stated without doubt.
- laterality: left, right, bilateral or null. Fill it only if the source states it.

Every extracted fact must have one evidence_id and the shortest exact quote from that source line.
The evidence_id must be one of the supplied [S#] or [C#] identifiers. Copy the quote
verbatim and contiguously from that source line; do not paraphrase, summarize, correct,
translate, or combine source lines. If no exact contiguous quote supports a fact,
omit that fact and do not invent an evidence_id or quote.
Keep diagnosis_evidence limited to lines that explicitly name or support the final diagnosis."""

RADIOLOGY_SCHEMA = {
    "type": "object",
    "properties": {
        "final_diagnosis": NULLABLE_STR,
        "diagnosis_evidence": {"type": "array", "items": EVIDENCE},
        "differential_diagnoses": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "evidence_id": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["text", "evidence_id", "quote"], "additionalProperties": False,
        }},
        "imaging_findings": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "text": {"type": "string"}, "modality": NULLABLE_STR, "sequence_or_phase": NULLABLE_STR,
                "sign": NULLABLE_STR, "value": NULLABLE_STR, "anatomy": NULLABLE_STR,
                "laterality": NULLABLE_STR, "polarity": {"type": "string", "enum": ["present", "absent", "uncertain", "unknown"]},
                "size": NULLABLE_STR, "certainty": NULLABLE_STR, "time": {"type": "string"},
                "evidence_id": {"type": "string"}, "quote": {"type": "string"},
            },
            "required": ["text", "modality", "sequence_or_phase", "sign", "value", "anatomy", "laterality", "polarity",
                         "size", "certainty", "time", "evidence_id", "quote"],
            "additionalProperties": False,
        }},
        "other_evidence": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "department": {"type": "string"},
                "time": {"type": "string"},
                "text": {"type": "string"}, "evidence_id": {"type": "string"}, "quote": {"type": "string"},
            },
            "required": ["department", "time", "text", "evidence_id", "quote"], "additionalProperties": False,
        }},
    },
    "required": ["final_diagnosis", "diagnosis_evidence", "differential_diagnoses", "imaging_findings",
                 "other_evidence"],
    "additionalProperties": False,
}

MAX_CASE_CHARS = 45000
DEPARTMENTS = {"pathology", "laboratory", "surgery", "clinical", "ecg", "endoscopy", "treatment", "other"}
TIMES = {"before", "at", "after", "unknown"}


def _side(value, source):
    if not re.search(r"\b(left|right|bilateral|bilaterally|both|lt|rt)\b", source, re.I):
        return None
    value = str(value or "").strip().lower()
    if value in {"bilateral", "bilaterally", "both"}:
        return "bilateral"
    return value if value in {"left", "right"} else None


def _modality(value):
    if value is None:
        return None
    v = str(value).lower()
    for name, words in (("PET", ("pet",)), ("CT", ("ct", "computed tomography")),
                        ("MRI", ("mri", "magnetic")),
                        ("ultrasound", ("ultraso", "echo", "sonograph")),
                        ("X-ray", ("x-ray", "radiograph"))):
        if any(re.search(r"\b" + w, v) for w in words):
            return name
    return "other"


def _allowed(value, allowed, default):
    if value is None:
        return None
    value = str(value).strip().lower()
    return value if value in allowed else default


def build_case_items(sentences: pd.DataFrame, captions: pd.DataFrame, case_ids):
    """Create one numbered evidence prompt per case, retaining complete source lines."""
    sentence_groups = {case_id: group for case_id, group in sentences.groupby("case_id", sort=False)}
    caption_groups = {case_id: group for case_id, group in captions.groupby("case_id", sort=False)}
    items, truncated = [], set()
    for case_id in case_ids:
        lines = []
        for sid, text in zip(
            sentence_groups.get(case_id, pd.DataFrame(columns=["sent_id", "text"]))["sent_id"],
            sentence_groups.get(case_id, pd.DataFrame(columns=["sent_id", "text"]))["text"],
        ):
            lines.append((f"[S{int(sid)}] {text}", "S"))
        for cid, text in zip(
            caption_groups.get(case_id, pd.DataFrame(columns=["caption_id", "text"]))["caption_id"],
            caption_groups.get(case_id, pd.DataFrame(columns=["caption_id", "text"]))["text"],
        ):
            lines.append((f"[C{int(cid)}] {text}", "C"))
        selected, used, dropped = [], 0, False
        for line, _kind in lines:
            if used + len(line) + 1 > MAX_CASE_CHARS:
                dropped = True
                continue
            selected.append(line)
            used += len(line) + 1
        if dropped:
            truncated.add(case_id)
        if selected:
            items.append((case_id, "Numbered case evidence:\n" + "\n".join(selected)))
    return items, truncated


def validate_extraction(case_ids, results: dict, sources: dict[str, dict[str, str]], truncated: set):
    """Return case summaries, source-verified fact rows, and rejected unsupported facts."""
    case_rows, fact_rows, rejected = [], [], []

    def retain(case_id, fact_type, fact, evidence):
        source_id = str(evidence.get("evidence_id", ""))
        quote = str(evidence.get("quote", ""))
        source = sources.get(case_id, {}).get(source_id)
        if source is None:
            rejected.append({"case_id": case_id, "fact_type": fact_type, "text": fact.get("text"),
                             "evidence_id": source_id, "quote": quote, "reason": "unknown_evidence_id"})
            return False
        match = quote_match(quote, source)
        if match != "exact":
            rejected.append({"case_id": case_id, "fact_type": fact_type, "text": fact.get("text"),
                             "evidence_id": source_id, "quote": quote, "reason": f"quote_{match}"})
            return False
        fact_rows.append({
            "case_id": case_id, "fact_type": fact_type, "text": fact.get("text"),
            "modality": _modality(fact.get("modality")), "sequence_or_phase": fact.get("sequence_or_phase"),
            "sign": fact.get("sign"), "value": fact.get("value"), "anatomy": fact.get("anatomy"),
            "laterality": _side(fact.get("laterality"), source), "polarity": fact.get("polarity"),
            "size": fact.get("size"), "certainty": fact.get("certainty"), "time": _allowed(fact.get("time"), TIMES, "unknown"),
            "department": _allowed(fact.get("department"), DEPARTMENTS, "other"), "evidence_id": source_id, "quote": quote,
            "quote_match": match,
        })
        return True

    for case_id in case_ids:
        record = results.get(case_id) or {}
        output = record.get("output") or {}
        error = record.get("error")
        diagnosis = output.get("final_diagnosis")
        diagnosis = str(diagnosis).strip() if diagnosis and str(diagnosis).strip() else None
        diagnosis_verified = False
        if diagnosis:
            diagnosis_evidence = output.get("diagnosis_evidence", [])
            for evidence in diagnosis_evidence:
                diagnosis_verified = retain(
                    case_id, "final_diagnosis", {"text": diagnosis}, evidence
                ) or diagnosis_verified
            if not diagnosis_verified:
                diagnosis = None
                if not diagnosis_evidence:
                    rejected.append({
                        "case_id": case_id, "fact_type": "final_diagnosis",
                        "text": output.get("final_diagnosis"), "evidence_id": None, "quote": None,
                        "reason": "diagnosis_without_evidence",
                    })
        case_rows.append({
            "case_id": case_id, "final_diagnosis": diagnosis, "error": error,
            "truncated": case_id in truncated,
        })
        for name, fact_type in (
            ("differential_diagnoses", "differential_diagnosis"),
            ("imaging_findings", "imaging_finding"),
            ("other_evidence", "other_evidence"),
        ):
            for fact in output.get(name, []):
                if isinstance(fact, dict):
                    retain(case_id, fact_type, fact, fact)

    columns = ["case_id", "fact_type", "text", "modality", "sequence_or_phase", "sign", "value",
               "anatomy", "laterality", "polarity", "size", "certainty", "time", "department",
               "evidence_id", "quote", "quote_match"]
    rejected_columns = ["case_id", "fact_type", "text", "evidence_id", "quote", "reason"]
    return (
        pd.DataFrame(case_rows, columns=["case_id", "final_diagnosis", "error", "truncated"]),
        pd.DataFrame(fact_rows, columns=columns),
        pd.DataFrame(rejected, columns=rejected_columns),
    )


def source_map(sentences: pd.DataFrame, captions: pd.DataFrame) -> dict[str, dict[str, str]]:
    sources: dict[str, dict[str, str]] = {}
    for row in sentences.itertuples(index=False):
        sources.setdefault(row.case_id, {})[f"S{int(row.sent_id)}"] = str(row.text)
    for row in captions.itertuples(index=False):
        sources.setdefault(row.case_id, {})[f"C{int(row.caption_id)}"] = str(row.text)
    return sources
