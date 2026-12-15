"""Step 5: structured extraction from captions and case texts with an LLM.

Every extracted marker keeps the quote that states it; `quote_match` records whether that quote
really occurs in the source text (a cheap hallucination check), and markers whose quote is not
there at all are dropped.
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd

from .diagnosis import check_diagnosis_sentences, veterinary
from .markers import canonical_marker, histochemical_name, implausible_marker, marker_type, normalize_result, serology_test

NULLABLE_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}
NULLABLE_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
RESULT = {"type": "string", "enum": ["positive", "negative", "equivocal", "not_stated"]}

MARKER_RULES = """Marker rules:
- One entry per marker. Split lists: "positive for CD34 and CD99 but negative for S100" gives three entries.
- Shorthand: "CK7+/CK20-" gives CK7 positive and CK20 negative.
- "result" is positive, negative, equivocal (the text says weak, equivocal or indeterminate without committing), or not_stated (the marker is named but no result is given).
- Loss of expression ("loss of INI1", "MLH1 lost", "absent BRG1") is negative with extent "lost"; "retained" expression is positive with extent "retained".
- A proliferation index ("Ki-67 30%", "MIB-1 labelling index of 5%") is positive with percent set to the number.
- "extent" holds qualifiers as written: diffuse, focal, patchy, weak, strong, membranous, nuclear, cytoplasmic; else null.
- "marker" is the marker name only (e.g. "CD34", "cytokeratin 7", "S-100"), without the result words.
- "quote" is the shortest exact span copied from the text that states this result.
- Histochemical stains (H&E, PAS, Congo red, Masson trichrome, Giemsa, Gram, Ziehl-Neelsen, GMS, reticulin, Perls) are not markers unless the text gives a result for them ("PAS-positive granules", "Congo red positive")."""

CAPTION_SYSTEM = f"""You extract facts from one figure caption of a published pathology case report.
Report only what the caption itself states. Never use outside knowledge and never guess.

Fields:
- markers: immunohistochemistry, immunofluorescence, in-situ hybridisation or stain results the caption gives.
- stains: stains or techniques named (e.g. H&E, PAS, immunohistochemistry, FISH, immunofluorescence).
- findings: microscopic findings described, as short phrases (e.g. "spindle cells in fascicles", "non-caseating granulomas"). Do not include marker results.
- diagnosis: the diagnosis or lesion name the caption states, else null.
- site: anatomical site or organ named, else null.
- magnification: as written (e.g. "x200", "original magnification 400x"), else null.
- describes_other_modality: true if the caption mainly describes a non-microscopic image (CT, MRI, X-ray, ultrasound, endoscopy, a clinical or gross photograph, a chart).

{MARKER_RULES}"""

CAPTION_SCHEMA = {
    "type": "object",
    "properties": {
        "markers": {"type": "array", "items": {
            "type": "object",
            "properties": {"marker": {"type": "string"}, "result": RESULT, "extent": NULLABLE_STR,
                           "percent": NULLABLE_NUM, "quote": {"type": "string"}},
            "required": ["marker", "result", "extent", "percent", "quote"], "additionalProperties": False}},
        "stains": {"type": "array", "items": {"type": "string"}},
        "findings": {"type": "array", "items": {"type": "string"}},
        "diagnosis": NULLABLE_STR,
        "site": NULLABLE_STR,
        "magnification": NULLABLE_STR,
        "describes_other_modality": {"type": "boolean"},
    },
    "required": ["markers", "stains", "findings", "diagnosis", "site", "magnification", "describes_other_modality"],
    "additionalProperties": False,
}

CASE_SYSTEM = f"""You read one patient case from a published case report, given as numbered sentences [S1], [S2], ...
Report only what the text states. Never add outside knowledge. Use JSON null, not the string "null".

Fields:
- final_diagnosis: the final diagnosis established for this patient, i.e. the condition the report is about, usually confirmed by pathology. Use the most specific name the text gives (e.g. "solitary fibrous tumour of the pleura", not "tumour"). Null if no final diagnosis is stated.
- diagnosis_stated: true only if the text explicitly states the final diagnosis.
- diagnosis_sentences: numbers of every sentence that names the final diagnosis (or a synonym or abbreviation of it) as this patient's diagnosis, whether suspected, considered or confirmed. They will be hidden to turn the case into a question, so include all of them; but do not include sentences that only report findings, marker results, imaging or margins without naming the diagnosis.
- diagnosis_basis: how the final diagnosis was established: histopathology, cytology, molecular, imaging, clinical, laboratory or other; null if not stated.
- differential_diagnoses: other diagnoses the text says were considered or excluded.
- primary_site: organ or anatomical site of the main lesion, else null.
- markers: every result of a test on the patient's tissue or cells reported anywhere in the text, with its sentence number: immunohistochemistry, immunofluorescence, in-situ hybridisation (including FISH) and molecular tests on the specimen (mutations, fusions, deletions). Not blood or serum tests (autoantibodies, ELISA, serum tumour markers).
- findings: microscopic (histological or cytological) findings, as short phrases with their sentence number. Do not include marker results, imaging or clinical findings.

{MARKER_RULES}"""

CASE_SCHEMA = {
    "type": "object",
    "properties": {
        "final_diagnosis": NULLABLE_STR,
        "diagnosis_stated": {"type": "boolean"},
        "diagnosis_sentences": {"type": "array", "items": {"type": "integer"}},
        "diagnosis_basis": {"anyOf": [{"type": "string", "enum": ["histopathology", "cytology", "molecular", "imaging",
                                                                  "clinical", "laboratory", "other"]},
                                      {"type": "null"}]},
        "differential_diagnoses": {"type": "array", "items": {"type": "string"}},
        "primary_site": NULLABLE_STR,
        "markers": {"type": "array", "items": {
            "type": "object",
            "properties": {"marker": {"type": "string"}, "result": RESULT, "extent": NULLABLE_STR,
                           "percent": NULLABLE_NUM, "sentence": {"type": "integer"}, "quote": {"type": "string"}},
            "required": ["marker", "result", "extent", "percent", "sentence", "quote"], "additionalProperties": False}},
        "findings": {"type": "array", "items": {
            "type": "object", "properties": {"text": {"type": "string"}, "sentence": {"type": "integer"}},
            "required": ["text", "sentence"], "additionalProperties": False}},
    },
    "required": ["final_diagnosis", "diagnosis_stated", "diagnosis_sentences", "diagnosis_basis",
                 "differential_diagnoses", "primary_site", "markers", "findings"],
    "additionalProperties": False,
}

CASE_MAX_CHARS = 45000


_CHAR_MAP = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-",
                           "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\uff0b": "+", "\u00d7": "x",
                           "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00b5": "u", "\u03bc": "u",
                           "\u03b1": "alpha", "\u03b2": "beta", "\u03ba": "kappa", "\u03bb": "lambda"})


def _prep(s: str) -> str:
    """Lower-case, unify dashes and Greek letters, and join hyphenated names (S-100 -> s100, Ki-67 -> ki67)."""
    s = str(s or "").translate(_CHAR_MAP).lower()
    return re.sub(r"(?<=[a-z0-9])-(?=[a-z0-9])", "", s)


def _compact(s: str) -> str:
    """_prep, then drop everything but letters, digits and + - % /."""
    return re.sub(r"[^a-z0-9+\-%/]", "", _prep(s))


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _prep(s))


def quote_match(quote: str, text: str) -> str:
    """exact: the quote occurs in the text (ignoring case, spacing, punctuation and dash variants);
    approximate: at least 80% of its words occur in the text; none otherwise.
    A quote with an ellipsis ("anti-BP 180 ... undetectable") is matched part by part."""
    parts = [x for x in re.split(r"\.{3,}|\u2026|\[\.\.\.\]", str(quote or "")) if _compact(x)]
    if len(parts) > 1:
        levels = [quote_match(x, text) for x in parts]
        return "none" if "none" in levels else "approximate" if "approximate" in levels else "exact"
    q = _compact(quote)
    if not q:
        return "none"
    if q in _compact(text):
        return "exact"
    qt = _tokens(quote)
    tt = set(_tokens(text))
    if qt and sum(t in tt for t in qt) / len(qt) >= 0.8:
        return "approximate"
    return "none"


def quote_in(quote: str, text: str) -> bool:
    return quote_match(quote, text) == "exact"


BASIS_MAP = [
    ("cytology", r"cytolog|fnac|fine.?needle|aspirat|smear"),
    ("molecular", r"molecular|genetic|sequenc|pcr|\bngs\b|karyotyp|\bfish\b|mutation|gene"),
    ("histopathology", r"histo|patholog|biops|microscop|immunohisto|\bihc\b|surgical|resection|autops|frozen"),
    ("imaging", r"imaging|radiolog|\bct\b|\bmri\b|ultrason|x-?ray|pet|scan"),
    ("laboratory", r"laborator|microbiolog|culture|serolog|blood|flow cytometr|antibod|biochem|urin"),
    ("clinical", r"clinical|physical|history|symptom|examination"),
]


def normalize_basis(value) -> str | None:
    """Map free-text diagnosis bases onto the schema's categories; the first listed basis wins."""
    if value is None:
        return None
    v = str(value).strip().lower()
    if not v or v in {"none", "null", "not stated", "unknown"}:
        return None
    first = re.split(r"[,;/]| and ", v)[0]
    for target in (first, v):
        for label, pattern in BASIS_MAP:
            if re.search(pattern, target):
                return label
    return "other"


_NULLISH = {"", "null", "none", "n/a", "na", "not stated", "not_stated", "unknown", "not applicable", "nil", "-"}


def none_if_blank(v):
    """The model sometimes writes the string "null" instead of null."""
    if v is None:
        return None
    t = str(v).strip()
    return None if t.lower() in _NULLISH else t


def clean_list(values) -> list[str]:
    return [t for t in (none_if_blank(x) for x in (values or [])) if t]


_TECHNIQUES = [
    ("IHC", r"immuno-?histo|immunostain|immunoperoxidase|^ihc\b|^immunohistochemical"),
    ("IF", r"immuno-?fluoresc|^d?if$|^dif\b"),
    ("FISH", r"^fish\b|fluorescence in situ"),
    ("ISH", r"^[cs]?ish\b|in situ hybridi"),
    ("EM", r"electron micro|^tem$|^em$"),
]


def canonical_stains(values) -> list[str]:
    """Stain and technique names as one spelling each (haematoxylin-eosin, HE -> H&E; immunohistochemical
    staining -> IHC). Magnifications written as stains ("X200") are dropped."""
    out = []
    for x in clean_list(values):
        low = x.strip().lower()
        if re.fullmatch(r"(?:original )?(?:magnification[\s:,]*)?[x\u00d7]?\s*\d+\s*[x\u00d7]?", low):
            continue
        name = histochemical_name(x) or next((c for c, pat in _TECHNIQUES if re.search(pat, low)), None) or x
        out.append(name)
    return list(dict.fromkeys(out))


def caption_key(caption: str) -> str:
    return hashlib.sha1(str(caption).encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------
def caption_items(images: pd.DataFrame):
    """One request per distinct caption. Returns (items, key_by_file)."""
    key_by_file = {f: caption_key(c) for f, c in zip(images["file"], images["caption"].fillna(""))}
    items, seen = [], set()
    for f, c in zip(images["file"], images["caption"].fillna("")):
        k = key_by_file[f]
        if k not in seen and c.strip():
            seen.add(k)
            items.append((k, f"Caption:\n{c.strip()}"))
    return items, key_by_file


def case_items(sentences: pd.DataFrame, case_ids):
    """One request per case: numbered sentences, cut at CASE_MAX_CHARS. Returns (items, truncated ids)."""
    items, truncated = [], set()
    groups = {cid: g for cid, g in sentences.groupby("case_id", sort=False)}
    for cid in case_ids:
        g = groups.get(cid)
        if g is None or not len(g):
            continue
        lines, total = [], 0
        for sid, text in zip(g["sent_id"], g["text"]):
            line = f"[S{sid}] {text}"
            if total + len(line) > CASE_MAX_CHARS:
                truncated.add(cid)
                break
            lines.append(line)
            total += len(line) + 1
        items.append((cid, "Case text:\n" + "\n".join(lines)))
    return items, truncated


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------
MARKER_COLUMNS = ["marker", "marker_type", "marker_raw", "result", "extent", "percent", "quote", "quote_match",
                  "quote_found"]


def _marker_row(m: dict, source_text: str) -> tuple[dict, str | None]:
    """(row, drop_reason). Rows with a drop reason go to the dropped table, not the marker table.
    The quote is checked by the caller (case quotes also against the whole case text)."""
    raw = str(m.get("marker", ""))
    pct = m.get("percent")
    try:
        pct = float(pct) if pct is not None else None
    except (TypeError, ValueError):
        pct = None
    canon = canonical_marker(raw)
    mtype = marker_type(raw, canon, m.get("quote") or "")
    result = normalize_result(m.get("result"))
    match = quote_match(m.get("quote"), source_text)
    row = {"marker": canon, "marker_type": mtype, "marker_raw": raw, "result": result,
           "extent": (str(m["extent"]).strip().lower() or None) if m.get("extent") else None, "percent": pct,
           "quote": m.get("quote"), "quote_match": match, "quote_found": match == "exact"}
    if not canon:
        return row, "empty_name"
    if serology_test(raw, m.get("quote"), source_text):
        return row, "lab_test"
    if mtype == "histochemical" and result == "not_stated":
        return row, "stain_named_without_result"
    return row, implausible_marker(raw, canon, mtype)


def _final_reason(row: dict, reason: str | None, seen: set, key: tuple) -> str | None:
    """Add the two checks that need the final quote match and the other rows."""
    if reason:
        return reason
    if row["quote_match"] == "none":
        return "quote_not_in_text"
    if key in seen:
        return "duplicate"
    seen.add(key)
    return None


def caption_tables(images: pd.DataFrame, key_by_file: dict, results: dict):
    """Returns (caption meta, image markers, dropped markers)."""
    meta_rows, marker_rows, dropped = [], [], []
    for f, cid, cap in zip(images["file"], images["case_id"], images["caption"].fillna("")):
        rec = results.get(key_by_file[f])
        out = (rec or {}).get("output") or {}
        err = (rec or {}).get("error") if rec else ("empty caption" if not cap.strip() else "not run")
        kept, seen = 0, set()
        for m in out.get("markers", []):
            if not (isinstance(m, dict) and m.get("marker")):
                continue
            row, reason = _marker_row(m, cap)
            reason = _final_reason(row, reason, seen, (row["marker"], row["result"], row["percent"]))
            if reason:
                dropped.append({"file": f, "case_id": cid, "source": "caption", "reason": reason, **row})
            else:
                marker_rows.append({"file": f, "case_id": cid, **row, "source": "caption"})
                kept += 1
        meta_rows.append({
            "file": f, "case_id": cid, "caption_key": key_by_file[f], "error": err,
            "stains": canonical_stains(out.get("stains")), "stains_mentioned": clean_list(out.get("stains")),
            "findings": clean_list(out.get("findings")),
            "diagnosis": none_if_blank(out.get("diagnosis")), "site": none_if_blank(out.get("site")),
            "magnification": none_if_blank(out.get("magnification")),
            "describes_other_modality": out.get("describes_other_modality"), "n_markers": kept,
        })
    markers = pd.DataFrame(marker_rows, columns=["file", "case_id", *MARKER_COLUMNS, "source"])
    dropped = pd.DataFrame(dropped, columns=["file", "case_id", "source", "reason", *MARKER_COLUMNS])
    return pd.DataFrame(meta_rows), markers, dropped


def case_tables(sentences: pd.DataFrame, case_ids, results: dict, truncated: set, split_of: dict):
    """Returns (cases, case markers, case findings, dropped markers).

    Cases get the diagnosis-sentence check (see diagnosis.py): diagnosis_sentences are the model's tags
    that name the diagnosis, diagnosis_mentions every sentence that names it, mask_sentences the union
    (what the benchmark hides). benchmark_eligible: a final diagnosis the model says is stated, that the
    text names, in a human case. pathology_based: established by histopathology, cytology or molecular
    tests (the benchmark can be reported for these cases separately).
    """
    by_case = {c: dict(zip(g["sent_id"], g["text"])) for c, g in sentences.groupby("case_id", sort=False)}
    case_rows, marker_rows, finding_rows, dropped = [], [], [], []
    for cid in case_ids:
        rec = results.get(cid)
        out = (rec or {}).get("output") or {}
        err = (rec or {}).get("error") if rec else "not run"
        sents = by_case.get(cid, {})
        full = " ".join(sents.values())
        top = max(sents) if sents else 0
        model_tags = sorted({int(s) for s in out.get("diagnosis_sentences", [])
                             if isinstance(s, (int, float)) and 1 <= s <= top})
        dx = none_if_blank(out.get("final_diagnosis"))
        site = none_if_blank(out.get("primary_site"))
        chk = check_diagnosis_sentences(sents, model_tags, dx, site)
        kept, seen = 0, set()
        for m in out.get("markers", []):
            if not (isinstance(m, dict) and m.get("marker")):
                continue
            sid = m.get("sentence")
            sid = int(sid) if isinstance(sid, (int, float)) and 1 <= sid <= top else None
            row, reason = _marker_row(m, sents.get(sid, "") if sid else "")
            if row["quote_match"] != "exact":   # wrong or missing sentence number: check the whole case text
                whole = quote_match(m.get("quote"), full)
                if whole == "exact" or (whole == "approximate" and row["quote_match"] == "none"):
                    row["quote_match"], row["quote_found"] = whole, whole == "exact"
            reason = _final_reason(row, reason, seen, (sid, row["marker"], row["result"], row["percent"]))
            if reason:
                dropped.append({"case_id": cid, "sent_id": sid, "source": "case_text", "reason": reason, **row})
            else:
                marker_rows.append({"case_id": cid, "sent_id": sid, **row, "source": "case_text"})
                kept += 1
        for fnd in out.get("findings", []):
            if isinstance(fnd, dict) and none_if_blank(fnd.get("text")):
                sid = fnd.get("sentence")
                sid = int(sid) if isinstance(sid, (int, float)) and 1 <= sid <= top else None
                finding_rows.append({"case_id": cid, "sent_id": sid, "text": str(fnd["text"]).strip()})
        stated = bool(out.get("diagnosis_stated")) and bool(dx)
        vet = veterinary(full, " ".join(sents[k] for k in sorted(sents)[:3]))
        case_rows.append({
            "case_id": cid, "split": split_of.get(cid), "error": err, "truncated": cid in truncated,
            "final_diagnosis": dx, "diagnosis_stated": stated,
            "diagnosis_sentences": chk["kept"], "diagnosis_sentences_model": model_tags,
            "diagnosis_sentences_removed": chk["removed"], "diagnosis_mentions": chk["mentions"],
            "mask_sentences": chk["mask"], "diagnosis_aliases": chk["aliases"],
            "diagnosis_in_text": bool(chk["mentions"]), "veterinary": vet,
            "benchmark_eligible": stated and bool(chk["mentions"]) and not vet,
            "pathology_based": normalize_basis(none_if_blank(out.get("diagnosis_basis")))
            in {"histopathology", "cytology", "molecular"},
            "diagnosis_basis": normalize_basis(none_if_blank(out.get("diagnosis_basis"))),
            "diagnosis_basis_raw": none_if_blank(out.get("diagnosis_basis")),
            "differential_diagnoses": clean_list(out.get("differential_diagnoses")),
            "primary_site": site, "n_markers": kept,
        })
    cases = pd.DataFrame(case_rows)
    markers = pd.DataFrame(marker_rows, columns=["case_id", "sent_id", *MARKER_COLUMNS, "source"])
    findings = pd.DataFrame(finding_rows, columns=["case_id", "sent_id", "text"])
    dropped = pd.DataFrame(dropped, columns=["case_id", "sent_id", "source", "reason", *MARKER_COLUMNS])
    for df in (markers, findings, dropped):
        df["sent_id"] = df["sent_id"].astype("Int64")
    return cases, markers, findings, dropped


def error_summary(errors: pd.Series, top: int = 5) -> list[str]:
    """Most common error messages, with digits and long tails collapsed so similar errors group together."""
    e = errors.dropna()
    if not len(e):
        return []
    keys = e.map(lambda x: re.sub(r"\d+", "N", str(x))[:110])
    return [f"{n:,} × {k}" for k, n in keys.value_counts().head(top).items()]
