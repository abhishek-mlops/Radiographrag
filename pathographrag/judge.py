"""Step 12: an LLM grades an answer (or a retrieved case's diagnosis) against the gold diagnosis.

It sees what the person filling the review sheets saw, and nothing more: the two diagnoses and their
MeSH headings, not the case. The rubric is the one the reviewer was given; its examples are not pairs
from the reviewed sheets (the sheets are what the judge is checked against).
"""
from __future__ import annotations

import hashlib

JUDGE_SYSTEM = """You grade a diagnosis against the reference (final) diagnosis of a published pathology case report, as a senior pathologist marking a resident's answer. You see only the two diagnoses, with the MeSH headings they were linked to when available (these can be wrong); you do not see the case.

grade:
- same: you would mark the answer correct. Synonyms, abbreviations and old or new names count (temporal arteritis for giant cell arteritis). So do extra details that do not contradict the reference (grade, differentiation, site, stage: "nodular basal cell carcinoma of the nose" for basal cell carcinoma), a more specific form of a broad reference (follicular lymphoma for B-cell lymphoma), the reference disease with minor details left out (squamous cell carcinoma of the larynx for keratinizing squamous cell carcinoma of the larynx), an infection named by its organism (Candida infection for candidiasis), and the main disease of a combined reference.
- related: partly right or close. A meaningful broader category (B-cell lymphoma for follicular lymphoma), a different subtype of the right disease (nodular sclerosis for mixed-cellularity classic Hodgkin lymphoma), a sibling a pathologist would weigh in the same differential (rhabdomyosarcoma for rhabdomyoma), extra detail that contradicts the reference (another grade, behaviour or invasion: invasive ductal carcinoma for ductal carcinoma in situ; for a carcinoma, another organ of origin: colorectal for gastric adenocarcinoma), a hedge between two different diseases one of which is right, or only the minor part of a combined reference.
- other: wrong. A different disease (dermatofibroma for keloid), a generic answer (tumour, malignant neoplasm, inflammation, infection), a hedge between two wrong diseases, or a condition linked to the reference without being it (its cause, complication or background disease: gallstones for gallbladder carcinoma; Paget disease of bone for osteosarcoma).
Two names for one disease joined by a slash are one answer. When torn between two grades, choose the lower one.

reason: one short sentence."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"grade": {"type": "string", "enum": ["same", "related", "other"]}, "reason": {"type": "string"}},
    "required": ["grade", "reason"],
    "additionalProperties": False,
}
GRADES = {"other": 0, "related": 1, "same": 2}


def judge_prompt(gold: str, gold_mesh: str, answer: str, answer_mesh: str) -> str:
    def mesh(x):
        x = str(x or "").strip()
        return x if x and x.lower() != "nan" else "(not linked)"
    return (f"Reference diagnosis: {str(gold).strip()}\nReference MeSH: {mesh(gold_mesh)}\n"
            f"Answer: {str(answer).strip()}\nAnswer MeSH: {mesh(answer_mesh)}")


def pair_key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


def grade_of(record: dict | None) -> int | None:
    """0 / 1 / 2 from a cached judge answer, None when it failed."""
    out = (record or {}).get("output") or {}
    g = str(out.get("grade", "")).strip().lower()
    return GRADES.get(g)
