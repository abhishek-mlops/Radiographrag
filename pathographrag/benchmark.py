"""Step 9: the masked-diagnosis benchmark.

For each eligible dev or test case (a stated final diagnosis, named in the text, human patient):
- the query is the case text without its mask_sentences (step 5) and the case's pathology images, with
  every caption span that names the diagnosis replaced by "[diagnosis withheld]";
- cases with an image that is a pixel duplicate of a graph image are dropped (the same picture published
  twice would let image retrieval find the answer);
- an LLM leak check reads the masked case together with the withheld diagnosis and names the words that still
  give it away (a synonym, an abbreviation, "treated for ..."). The model knows the answer and reads it into
  typical findings too, so a claim is screened (the words must be in the case and be more than marker
  results or generic words) and then judged on its own,
  without the case: does this phrase name the diagnosis? Words that do are masked wherever they occur (the
  rest of the sentence stays as evidence) and the case is checked again, up to three rounds; a case still
  leaking after that is dropped;
- the gold diagnosis is linked to MeSH with the step 7 linker (with its ancestors, so a prediction of a
  child concept can be credited), and the case's markers are kept as the gold marker profile.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .diagnosis import _view, diagnosis_profile, tokens
from .encoders import near_duplicates

MASK = "[diagnosis withheld]"
GLUE = {"cell", "of", "the", "and", "type", "with", "like", "tumor", "neoplasm", "lesion", "disease", "syndrome"}

LEAK_SYSTEM = """You check a medical case report from which the final diagnosis has been removed, so that it can serve as a test question. You are told the withheld diagnosis. Find the places where the remaining text still NAMES it.

A leak is a word or phrase that names the withheld diagnosis:
- its name with the site, grade, stage or side left out ("lipoma" when the diagnosis is gastric lipoma);
- a synonym or older name ("haemangiopericytoma" for solitary fibrous tumour, "anaplastic meningioma" for sarcomatous meningioma);
- an abbreviation of it ("SFT");
- a more specific form or subtype of it ("signet ring cell carcinoma" or "moderately differentiated adenocarcinoma" when the diagnosis is adenocarcinoma or colon cancer);
- any one part of a combined diagnosis (each disease of "X with Y");
- the organism behind an infection, in full or abbreviated ("Toxoplasma gondii", "T. gondii", "MTB");
- a treatment or test named after it ("antituberculous therapy", "ATT", "antimalarial treatment");
- a statement that the patient has or was treated for it ("treated for syphilis": the words are "syphilis").

These are NOT leaks, however typical of the diagnosis they are:
- findings, marker or test results, imaging, history, treatment ("positive RPR serology", "SMARCB1-deficient", "honeycomb change", "spindle cells");
- a broader category ("carcinoma" for squamous cell carcinoma, "meningioma" for meningothelial meningioma);
- other diagnoses that were considered, excluded or that the lesion resembled;
- the placeholder [diagnosis withheld].

For each leak give the item ("S12" for sentence [S12], "C3" for caption [C3]) and the words that name the diagnosis, copied exactly from that item (a few words, not the whole sentence). Return an empty list when nothing names it."""

LEAK_SCHEMA = {
    "type": "object",
    "properties": {
        "leaks": {"type": "array", "items": {
            "type": "object",
            "properties": {"item": {"type": "string"}, "words": {"type": "string"}},
            "required": ["item", "words"], "additionalProperties": False}},
    },
    "required": ["leaks"],
    "additionalProperties": False,
}

_FINDING_WORDS = re.compile(r"\b(?:positiv\w*|negativ\w*|deficien\w*|express\w*|stain\w*|immunoreactiv\w*|"
                            r"reactiv\w*|loss|retained|mutat\w*|amplif\w*|rearrange\w*|fusion|serolog\w*|titer|titre)\b",
                            re.I)
_NOT_DISEASES = {"diagnosis", "prognosis", "analysis", "basis", "hypothesis", "emphasis", "synthesis", "thesis"}


def term_pattern(words: str) -> re.Pattern:
    """The words as written, any case, any spacing, hyphen or apostrophe between them ("non-Hodgkin's" finds
    "non Hodgkin’s"), whole words, singular or plural ("lipoma" finds "Lipomas", "stones" finds "stone")."""
    toks = re.findall(r"[A-Za-z0-9]+", str(words))
    if not toks:
        return re.compile(r"(?!x)x")
    last = toks[-1]
    forms = {last}
    if len(last) > 3 and last[-1].lower() == "s" and last[-2:].lower() not in ("ss", "us", "is"):
        forms.add(last[:-1])                                             # stones -> stone
        if last[-2:].lower() == "es" and re.search(r"(?:s|x|z|ch|sh)$", last[:-2], re.I):
            forms.add(last[:-2])                                         # abscesses -> abscess
    alt = "(?:" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + ")"
    sep = r"[\s\-'’‘`/]+"
    lettered = [t for t in toks if any(c.isalpha() for c in t)]
    abbreviation = lettered and all(sum(c.isupper() for c in t) >= 2 and not any(c.islower() for c in t)
                                    for t in lettered)          # "MM" is not the unit "mm"
    return re.compile(r"(?<![A-Za-z0-9])" + "".join(re.escape(t) + sep for t in toks[:-1]) + alt
                      + r"(?:e?s)?(?![A-Za-z0-9])", 0 if abbreviation else re.I)


_GENUS = re.compile(r"^([A-Z][a-z]{3,}(?:us|um|ia|a|es|as|er|on|or|ix|is))\s+([a-z]{3,})$")


def mask_forms(words: str) -> list[str]:
    """What to mask for one accepted leak: the words, and for an organism ("Rhizopus oryzae") also the genus on
    its own and the abbreviated name ("Rhizopus", "R. oryzae")."""
    w = str(words).strip()
    out = [w]
    m = _GENUS.match(w)
    if m and not re.search(r"omas?$", m.group(2)):
        out += [m.group(1), f"{m.group(1)[0]}. {m.group(2)}"]
    return out


def mask_term(text: str, words: str) -> tuple[str, int]:
    return term_pattern(words).subn(MASK, str(text or ""))


def _is_marker(piece: str) -> bool:
    from .markers import canonical_marker, known_markers
    return len(piece) >= 2 and any(c.isdigit() or c.isupper() for c in piece) and canonical_marker(piece) in known_markers()


def screen_leak(words: str, item_text: str, profile: dict, diagnosis: str) -> str:
    """What to do with one leak claim, before asking anyone: 'accept' (the case's own abbreviation of the
    diagnosis), 'judge' (ask, without the case, whether the words name the diagnosis), or why it is rejected
    outright: empty (only the placeholder), too_long, not_in_text, generic ("the lesion") or marker_or_finding
    (only marker names and result words: "SMARCB1-deficient")."""
    from .diagnosis import GENERIC, STOP, tokens
    w = str(words or "").strip().strip("\"'.,;:()[]")
    if not w or "withheld" in w.lower():
        return "empty"
    if len(w.split()) > 12:
        return "too_long"
    if not term_pattern(w).search(str(item_text or "")):
        return "not_in_text"
    pieces = re.findall(r"[A-Za-z0-9/+.]+", w)
    toks = [t for t in tokens(w) if t not in STOP]
    if not toks or all(t in GENERIC for t in toks):
        return "generic"
    upper = {re.sub(r"[^a-z0-9]", "", p.lower()) for p in pieces if sum(c.isupper() for c in p) >= 2}
    aliases = set(profile.get("aliases", ()))
    if any(u in aliases or (u.endswith("s") and u[:-1] in aliases) for u in upper):
        return "accept"                                              # "SFT", "NMs"
    markers = {t for p in pieces if _is_marker(p) for t in tokens(p)}
    content = [t for t in toks if t not in GENERIC and t not in markers and not _FINDING_WORDS.fullmatch(t)
               and not t.isdigit()]
    if not content:
        return "marker_or_finding"
    return "judge"          # incl. part of the diagnosis's own words: "hemangiopericytoma" for the anaplastic one


def parse_leaks(output: dict, sentences: dict, captions: dict, profile: dict, diagnosis: str):
    """A leak-check answer as (accepted, to_judge, rejected): [(item, words)], [(item, words)],
    [(item, words, reason)]. sentences: {sent_id: text}; captions: {index: text}."""
    ok, judge, bad = [], [], []
    for leak in (output or {}).get("leaks") or []:
        item, words = str(leak.get("item", "")).strip(), str(leak.get("words", ""))
        m = re.fullmatch(r"\[?\s*([SC])\s*(\d+)\s*\]?", item, re.I)
        if not m:
            bad.append((item, words, "bad_item"))
            continue
        kind, i = m.group(1).upper(), int(m.group(2))
        text = (sentences if kind == "S" else captions).get(i)
        if text is None:
            bad.append((item, words, "no_such_item"))
            continue
        if not term_pattern(words).search(text):          # the model often cites the neighbouring sentence
            pat = term_pattern(words)
            other = [(k, j, t) for k, d in (("S", sentences), ("C", captions)) for j, t in d.items() if pat.search(t)]
            if other:
                kind, i, text = other[0]
        verdict, clean_words = screen_leak(words, text, profile, diagnosis), words.strip().strip("\"'.,;:()[]")
        if verdict == "accept":
            ok.append((f"{kind}{i}", clean_words))
        elif verdict == "judge":
            judge.append((f"{kind}{i}", clean_words))
        else:
            bad.append((f"{kind}{i}", words, verdict))
    return ok, judge, bad


# The second opinion: does this phrase, on its own, name the diagnosis? Asked without the case, so the model
# cannot read the answer into a typical finding.
JUDGE_SYSTEM = """You compare a phrase taken from a medical case report with the case's final diagnosis. Say how the phrase, read on its own, relates to the diagnosis:
- same: it names the same disease, possibly shortened or without the site, grade, stage, side, extent or pattern ("lipoma" for gastric lipoma, "hemangiopericytoma" for anaplastic hemangiopericytoma, "hepatocellular carcinoma" for poorly differentiated HCC, "pulmonary adenocarcinoma" for metastatic lung adenocarcinoma, "cutaneous lupus" for cutaneous lupus erythematosus, "psoriasis" for linear psoriasis), or, for an infection, the organism that causes it ("Rhizopus oryzae" for mucormycosis, "Echinococcus granulosus" for hydatid disease);
- synonym: another, older or newer name for the same disease ("haemangiopericytoma" for solitary fibrous tumour, "meningococcal disease" for Neisseria meningitidis infection, "follicular helper T-cell lymphoma, angioimmunoblastic type" for angioimmunoblastic T-cell lymphoma, "gingival overgrowth" for gingival hyperplasia);
- abbreviation: an abbreviation of the diagnosis ("SFT", "RCC" for renal adenocarcinoma);
- more_specific: a more specific form or subtype of the diagnosis ("undifferentiated carcinoma of the ovary" for ovarian cancer);
- broader: a wider category that covers several distinct diseases or subtypes ("carcinoma" for squamous cell carcinoma, "liposarcoma" for myxoid liposarcoma, "high-grade sarcoma" for dedifferentiated liposarcoma, "placenta accreta spectrum" for placenta percreta);
- different_disease: another disease, such as a cause, a complication, an associated disease or one it resembles ("rheumatic fever" for rheumatic heart disease, "acute myeloid leukaemia" for myeloid sarcoma);
- finding: a finding, test or marker result, imaging, procedure, treatment or description that does not name a disease, even a descriptive word that also appears in the diagnosis ("expression of CD20 by neoplastic B lymphocytes", "mucus-like stroma", "multilocular-cystic" for thymoma with multilocular-cystic formation)."""

RELATIONS = ["same", "synonym", "abbreviation", "more_specific", "broader", "different_disease", "finding"]
NAMES_IT = {"same", "synonym", "abbreviation", "more_specific"}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"relation": {"type": "string", "enum": RELATIONS}},
    "required": ["relation"],
    "additionalProperties": False,
}


def judge_prompt(diagnosis: str, words: str) -> str:
    return f"Diagnosis: {diagnosis}\nPhrase: {words}"


# ---------------------------------------------------------------------------
# Gold check: is the recorded final diagnosis the one the text states?
# ---------------------------------------------------------------------------
GOLD_SYSTEM = """You check the final diagnosis recorded for a medical case report. You get the article's title and keywords, the report's sentences, numbered [S1], [S2] ..., and the diagnosis that an earlier reading recorded.

The final diagnosis is the conclusion the authors reached for this patient after the whole workup (for example the resection, not an earlier biopsy), as the text states it. It is not a differential diagnosis, a disease the case was compared with or that was only considered, a suspected diagnosis that was later revised, a descriptive biopsy finding, or a complication. The title and keywords usually name it: use them to tell the final diagnosis from mimics and to read abbreviations.

Return:
- final_diagnosis: the final diagnosis in the text's own words. If it contains an abbreviation that the text, title or keywords define, write it out as they define it; if none of them defines it, keep the abbreviation. Never guess what an abbreviation stands for. Check any abbreviation the recorded diagnosis spells out: if the title, keywords or text spell it differently ("KFD" as Kikuchi-Fujimoto disease, not Kawasaki-like fulminant disease), the recorded one is wrong.
- sentence: the number of the sentence that states it.
- same: true if the recorded diagnosis names the same disease. Answer false only if it names a different disease, an earlier diagnosis that was later revised, or spells out an abbreviation differently from the text. Missing grade, stage, extent, site, cause, complications or other detail do NOT make it different: answer true, and do not add such detail to final_diagnosis."""

GOLD_SCHEMA = {
    "type": "object",
    "properties": {"final_diagnosis": {"type": "string"}, "sentence": {"type": "integer"}, "same": {"type": "boolean"}},
    "required": ["final_diagnosis", "sentence", "same"],
    "additionalProperties": False,
}


def gold_prompt(recorded: str, sentences: list[tuple[int, str]], title: str = "", keywords: str = "") -> str:
    head = [f"Recorded final diagnosis: {recorded}", "", f"Article title: {title or '(none)'}"]
    if keywords:
        head.append(f"Keywords: {keywords}")
    return "\n".join(head + ["", "Case text:"] + [f"[S{i}] {t}" for i, t in sentences])


def marker_named(dx) -> bool:
    """The diagnosis carries a marker's name ("IgG4-related disease", "AML with RUNX1::RUNX1T1"): its key evidence
    cannot be shown without naming it, so these questions are flagged for a separate analysis."""
    dx = str(dx or "")
    return bool(re.search(r"::|\banti-[A-Z]", dx)) or any(_is_marker(p) for p in re.findall(r"[A-Za-z0-9]+", dx))


def unsupported_expansion(dx) -> str | None:
    """A diagnosis written "long form (ABBR)" whose long form does not fit the letters (a letter of ABBR
    starting no word, and a word whose initial ABBR lacks): "Leydig cell endocervical hyperplasia (LEGH)"
    for lobular endocervical glandular hyperplasia. Returns ABBR, to be used alone."""
    from .diagnosis import STOP
    for m in re.finditer(r"([A-Za-z][\w\-, ]+?)\s*\(\s*([A-Z][A-Za-z0-9\-]{1,11})\s*\)", str(dx or "")):
        long_, short = m.group(1), m.group(2)
        letters = [c.lower() for c in re.sub(r"-?G\d$|\d+$", "", short) if c.isalpha()]
        words = [w.lower() for w in re.findall(r"[A-Za-z]+", long_) if w.lower() not in STOP]
        if len(letters) < 3 or not words:
            continue
        words = words[-(len(letters) + 3):]
        i, missed, used, last = 0, 0, set(), None
        for c in letters:                             # each letter, in order, as a word's initial ...
            j = next((k for k in range(i, len(words)) if words[k][0] == c), None)
            if j is None:
                if last is None or c not in words[last][1:]:
                    missed += 1                       # ... or inside the word before ("gastroIntestinal")
            else:
                used.add(j)
                i, last = j + 1, j
        first = min(used) if used else len(words)
        unused = [k for k in range(first, len(words)) if k not in used]
        if missed >= 1 and unused:
            return short
    return None


def nonspecific(dx) -> bool:
    """A diagnosis naming no disease ("chronic inflammatory process", "reactive changes"): not a fair question."""
    from .diagnosis import content_tokens
    vague = {"chronic", "acute", "subacute", "inflammatory", "inflammation", "process", "reactive", "change",
             "finding", "tissue", "nonspecific", "non", "specific", "unspecified", "unknown", "origin", "lesion",
             "abnormality", "pathology", "condition", "disorder", "granulation"}
    return not [t for t in content_tokens(dx) if t not in vague]


def bare_abbreviation(dx) -> bool:
    """The diagnosis is only abbreviations ("ED", "PVNS", "IgG4-RD"): nothing to mask or link by."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", str(dx or ""))
    return bool(words) and all(sum(c.isupper() for c in w) >= 2 for w in words)


def check_gold(output: dict, recorded: str, sentences: dict, full_text: str, extra: str = "") -> tuple[str, str]:
    """(status, diagnosis to use). status: same, corrected, expanded (an abbreviation written out as the text
    defines it), unverified (a correction whose words are not in the sentence cited or its neighbours: the
    recorded one is kept) or error."""
    from .diagnosis import GENERIC, abbreviations, content_tokens, same_word, tokens
    o = output or {}
    new = re.sub(r"\s+", " ", str(o.get("final_diagnosis") or "")).strip().strip(".")
    sid = o.get("sentence")
    bare = bare_abbreviation(recorded)
    abbrs = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", str(recorded)) if sum(c.isupper() for c in w) >= 2]
    spelled = [a for a in abbrs if not re.search(rf"(?<![A-Za-z0-9]){re.escape(a)}(?![A-Za-z0-9])", new)]
    if not new:
        return "error", recorded
    if o.get("same") and not (bare and new.lower() != str(recorded).lower()) and not spelled:
        return "same", recorded
    if not isinstance(sid, int) or sid not in sentences or len(new.split()) > 25:
        return "unverified", recorded
    near = " ".join(sentences.get(k, "") for k in (sid - 1, sid, sid + 1))
    defs = " ".join(lf for sf, lf in abbreviations(full_text + " " + extra) if re.search(rf"\b{re.escape(sf)}\b", near))
    where = tokens(near + " " + defs + " " + extra)              # extra: the title and keywords
    want = content_tokens(new) or tokens(new)
    found = sum(any(same_word(t, w) for w in where) for t in want)
    if not want or found / len(want) < 0.6:
        return "unverified", recorded
    if bare:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(str(recorded).strip())}(?![A-Za-z0-9])", new):
            return "same", recorded                 # "DLBCL, NOS (GCB type ...)" is not an expansion of DLBCL
        head = re.split(r"\s*[,(;]", new, maxsplit=1)[0].strip()
        return "expanded", (head if content_tokens(head) else new)   # the name only, not "(GCB type per Hans ...)"
    from .diagnosis import STOP, expand_abbreviations
    local = dict(abbreviations(full_text + " " + extra))

    def spelled_out(x):                             # "complete KD" -> "complete Kawasaki disease"
        return expand_abbreviations(str(x), local)

    def words(x):                                   # "non-metastatic" is a stage word too
        return set(content_tokens(re.sub(r"\bnon-?\s*(?=[a-z]+)(\w+)", lambda m: m.group(1) if m.group(1) in GENERIC
                                         else m.group(0), spelled_out(x), flags=re.I)))
    if o.get("same") and spelled and spelled_out(recorded) != recorded:
        return "expanded", spelled_out(recorded)   # the recorded words, abbreviations written out as defined
    old_w, new_w = words(recorded), words(new)
    replaced = {t for t in tokens(spelled_out(recorded)) if t not in STOP} - \
        {t for t in tokens(spelled_out(new)) if t not in STOP}
    if new_w <= old_w or (old_w <= new_w and not replaced):
        return "same", recorded                     # less detail, or only detail added ("massive necrotic ...");
    if _RESPONSE.search(new) and not _RESPONSE.search(str(recorded)):
        return "same", recorded                     # "pathologic complete response" is a treatment result, not a disease
    new_t, old_t = set(tokens(new)), set(tokens(recorded))
    head = (content_tokens(spelled_out(recorded)) or [None])[-1]
    if new_t & _EVENTS and not old_t & _EVENTS and head and not any(same_word(head, t) for t in new_t):
        return "same", recorded                     # "parathyroid apoplexy": an event in the parathyroid adenoma
    return ("expanded" if o.get("same") and spelled else "corrected"), new   # "classic" -> "dedifferentiated" is real


_RESPONSE = re.compile(r"\b(?:(?:complete|partial|major)\s+(?:pathologic(?:al)?\s+)?(?:response|remission)|pCR|"
                       r"no residual (?:tumou?r|disease|carcinoma)|tumou?r regression|regression grade|ypT0)\b", re.I)
_EVENTS = {"apoplexy", "rupture", "torsion", "hemorrhage", "haemorrhage", "perforation", "infarction", "infarct",
           "obstruction", "intussusception", "hematoma", "reaction", "iris", "flare", "complication"}


# ---------------------------------------------------------------------------
# Caption masking
# ---------------------------------------------------------------------------
_MARKER_AFTER = re.compile(r"\s*(?:-?\s*Ag\b|antigens?\b|levels?\b|values?\b|"
                           r"(?:\(|:|=|of|was|is|at)?\s*\d+(?:[.,]\d+)?\s*(?:ng|µg|ug|mg|pg|m?I?U|U|kU)\s*/)", re.I)


def _protect(text: str, profile: dict) -> tuple[str, list[str]]:
    """Hide abbreviations used as a measured marker ("SCC antigen", "SCC 2.2 ng/mL" in a squamous cell carcinoma
    case) from the masking; _restore puts them back."""
    kept = []

    def sub(m):
        w = m.group(0)
        key = re.sub(r"[^a-z0-9]", "", w.lower())
        if sum(c.isupper() for c in w) >= 2 and key in profile["aliases"] and _MARKER_AFTER.match(m.string, m.end()):
            kept.append(w)
            return f"\ue000{len(kept) - 1}\ue001"
        return w
    return re.sub(r"[A-Za-z0-9][A-Za-z0-9'\-]*", sub, str(text or "")), kept


def _restore(text: str, kept: list[str]) -> str:
    return re.sub("\ue000(\\d+)\ue001", lambda m: kept[int(m.group(1))], text)


def _mask_binomials(text: str, profile: dict) -> tuple[str, int]:
    """An organism of the diagnosis written in full or abbreviated ("Strongyloides stercoralis", "S. stercoralis")."""
    n = 0
    for genus, species in profile.get("binomials", ()):
        pat = re.compile(rf"\b{genus[0].upper()}(?:{re.escape(genus[1:]) if len(genus) > 1 else '[a-z]+'}|\.)\s*"
                         rf"{re.escape(species)}\w*", re.I if len(genus) > 1 else 0)
        text, k = pat.subn(MASK, text)
        n += k
    for genus in profile.get("genera", ()):                  # "Echinococcus granulosus", then "E. granulosus"
        full = re.compile(rf"\b{genus[0].upper()}{re.escape(genus[1:])}(?:\s+([a-z]{{4,}}))?\b", re.I)
        species = {m.group(1) for m in full.finditer(text) if m.group(1) and _GENUS_SPECIES.search(m.group(1))}
        text, k = full.subn(lambda m: MASK if not m.group(1) or m.group(1) in species
                            else MASK + " " + m.group(1), text)
        n += k
        for sp in species:
            text, k = re.subn(rf"\b{genus[0].upper()}\.\s*{re.escape(sp)}\b", MASK, text)
            n += k
    return text, n


_GENUS_SPECIES = re.compile(r"(?:is|us|um|ae|i|a|ii|ens|ans|ata|ica|ensis|alis|oides|ella|ei|ium|ax|ex|osus|osa)$")


_CELL_NOUN = re.compile(r"[\s\-]+(?:cells?|lymphocytes?|nuclei|nucleoli|histiocytes?|neutrophils?|cytoplasm|"
                        r"blasts?|plasma cells?)\b", re.I)


def mask_words(text: str, profile: dict) -> tuple[str, int]:
    """Last resort before hiding a sentence: every word of each part the sentence names, and the abbreviations,
    replaced one by one ("adenocarcinoma, likely of pulmonary origin")."""
    from .diagnosis import _has, _needed
    t, kept = _protect(text, profile)
    words = set(tokens(t))
    hit = [c for c in profile["components"] if not c.get("phrase")      # "giant cells" stays: a finding
           and sum(_has(w, words) for w in c["words"]) >= _needed(len(c["words"])) and _has(c["head"], words)]
    targets = {w for c in hit for w in c["words"]}
    n = 0

    def sub(m):
        nonlocal n
        w = m.group(0)
        if _CELL_NOUN.match(m.string, m.end()):           # "large lymphocytes", "clear cells": morphology
            return w
        key = re.sub(r"[^a-z0-9]", "", w.lower())
        if (sum(c.isupper() for c in w) >= 2 and (key in profile["aliases"] or key.rstrip("s") in profile["aliases"])) \
                or any(_same(x, d) for x in tokens(w) for d in targets):
            n += 1
            return MASK
        return w
    t = re.sub(r"[A-Za-z0-9][A-Za-z0-9'\-]*", sub, t)
    t = re.sub(rf"{re.escape(MASK)}(?:[\s\-/]+{re.escape(MASK)})+", MASK, t)
    return _restore(t, kept), n


def mask_sentence(text: str, profile: dict, flagged: bool = False) -> tuple[str, str]:
    """(new text, what happened: unchanged, masked or hidden). The diagnosis's name is masked in place; if
    the sentence still names it (flagged: step 5 marked it), its words are masked one by one; if even
    that leaves it named, the sentence is hidden."""
    from .diagnosis import names_diagnosis
    protected, kept = _protect(text, profile)
    names = flagged or names_diagnosis(protected, profile)
    m, _ = mask_spans(text, profile)
    if names and names_diagnosis(_protect(m, profile)[0], profile):
        m, _ = mask_words(m, profile)
        if names_diagnosis(_protect(m, profile)[0], profile):
            return "", "hidden"
    return m, ("unchanged" if m == text else "masked")


def mask_spans(text: str, profile: dict) -> tuple[str, int]:
    """Replace each run of words that names the diagnosis ("solitary fibrous tumour", "SFT",
    "signet-ring cell adenocarcinoma") by MASK. A run is consecutive diagnosis words and glue words ("cell",
    "of", "tumour"); it is masked only if it contains an abbreviation of the diagnosis or enough of one part's
    distinctive words (the sentence rule: 1 of 1, 2 of 2 or 3, then more than half), so "fibrous stroma" in a
    solitary fibrous tumour case stays visible."""
    from .diagnosis import _needed
    text, kept = _protect(str(text or ""), profile)
    text, n_bin = _mask_binomials(text, profile)
    words = list(re.finditer(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text))
    comps = profile["components"]
    distinctive = {w for c in comps for w in c["words"]}
    aliases = profile["aliases"]
    stop_glue = {"of", "the", "and", "with"}
    site_words = set(profile.get("site", ())) & set(profile.get("dx_tokens", ()))   # "gastrointestinal" of GIST

    def info(m):
        w = m.group(0)
        toks = tokens(w)
        toks += [t[4:] for t in toks if t.startswith("anti") and len(t) > 8]     # "antituberculosis"
        upper = re.sub(r"[^a-z0-9]", "", w.lower()) if sum(c.isupper() for c in w) >= 2 else None
        parts = [re.sub(r"[^a-z0-9]", "", x.lower()) for x in w.split("-") if sum(c.isupper() for c in x) >= 2]
        if upper and (upper in aliases or (upper.endswith("s") and upper[:-1] in aliases)
                      or any(x in aliases for x in parts)):
            return "alias", toks
        if toks and any(any(_same(t, d) for d in distinctive) for t in toks):
            return "dx", toks
        if w.lower() in stop_glue or (toks and all(t in GLUE for t in toks)):
            return "glue", toks
        if toks and all(t in site_words for t in toks):
            return "site", toks                              # joins a run only from the left: "Gastrointestinal"
        return None, toks

    meta = [info(m) for m in words]
    spans, i = [], 0
    while i < len(words):
        if meta[i][0] in ("dx", "alias"):
            a = i
            while a - 1 >= 0 and meta[a - 1][0] in ("glue", "site") and words[a - 1].group(0).lower() not in stop_glue \
                    and _adjacent(text, words[a - 1], words[a]):
                a -= 1                                       # "cell" before a dx word joins the run

            def extend(gap: bool) -> int:
                b, used = i, False
                while True:
                    if b + 1 < len(words) and meta[b + 1][0] in ("dx", "alias", "glue") \
                            and _adjacent(text, words[b], words[b + 1]):
                        b += 1
                    elif (gap and not used and b + 2 < len(words) and meta[b + 1][0] is None
                          and meta[b + 2][0] in ("dx", "alias") and _adjacent(text, words[b], words[b + 1])
                          and _adjacent(text, words[b + 1], words[b + 2])):
                        b, used = b + 2, True                # one inserted word: "solitary anaplastic fibrous tumour"
                    else:
                        break
                while b > i and words[b].group(0).lower() in stop_glue:
                    b -= 1                                   # never end on "of", "the" ...
                return b

            def names(b: int, start: int | None = None) -> bool:
                run = [meta[k] for k in range((a if start is None else start), b + 1)]
                run_tokens = {t for _, toks in run for t in toks}
                return any(k == "alias" for k, _ in run) or any(
                    sum(any(_same(t, w) for t in run_tokens) for w in c["words"]) >= _needed(len(c["words"]))
                    and any(_same(t, c["head"]) for t in run_tokens)
                    and (not c.get("phrase") or re.search(c["phrase"], " ".join(
                        words[k].group(0) for k in range((a if start is None else start), b + 1)), re.I))
                    for c in comps)

            b = extend(False)
            if not names(b):
                bg = extend(True)        # bridge one word only if what follows it does not name the diagnosis alone
                gap = next((k for k in range(i + 1, bg + 1) if meta[k][0] is None), None)
                b = bg if names(bg) and gap is not None and not names(bg, gap + 1) else None
            if b is not None:
                spans.append((words[a].start(), words[b].end()))
            i = (b if b is not None else extend(False)) + 1
        else:
            i += 1
    out, last = [], 0
    for a, b in spans:
        out += [text[last:a], MASK]
        last = b
    out.append(text[last:])
    masked = re.sub(rf"{re.escape(MASK)}\s*/\s*[a-z]{{4,}}\b", MASK, "".join(out))
    return _restore(masked, kept), len(spans) + n_bin


def _same(a, b):
    from .diagnosis import same_word
    return a == b or (len(a) >= 8 and same_word(a, b))


def _adjacent(text, m1, m2) -> bool:
    """Only spaces, hyphens or a slash between two words (a run stops at commas and full stops)."""
    return re.fullmatch(r"[\s\-/]*", text[m1.end():m2.start()]) is not None


def caption_names_diagnosis(caption: str, profile: dict) -> bool:
    from .diagnosis import names_diagnosis
    return names_diagnosis(caption, profile, _view(caption, profile))


# ---------------------------------------------------------------------------
# Duplicate images between held-out and graph cases
# ---------------------------------------------------------------------------
def pixel_duplicates(held: pd.DataFrame, graph: pd.DataFrame, embeddings: list[np.ndarray], root, threshold=0.95,
                     max_hamming: int = 10) -> pd.DataFrame:
    """Held-out images whose nearest graph image (in any of the embedding spaces) is also a pixel near-duplicate
    (difference-hash Hamming distance <= max_hamming), as the split defined duplicates; flat pictures are skipped. held / graph: rows with
    file, case_id, relpath, emb_row (one column per embedding: emb_row_0, emb_row_1, ...)."""
    from pathlib import Path

    from .split import dhash, hamming
    rows, cache = [], {}

    def h(rel):
        if rel not in cache:
            cache[rel] = dhash(Path(root) / rel)
        return cache[rel]

    for e, emb in enumerate(embeddings):
        col = f"emb_row_{e}"
        hq, gq = held[held[col] >= 0], graph[graph[col] >= 0]
        if not len(hq) or not len(gq):
            continue
        best, arg = near_duplicates(emb[hq[col].values], emb[gq[col].values])
        for i in np.nonzero(best >= threshold)[0]:
            a, b = hq.iloc[i], gq.iloc[arg[i]]
            ha, hb = h(a["relpath"]), h(b["relpath"])
            if _informative(ha) and _informative(hb) and hamming(ha, hb) <= max_hamming:
                rows.append({"file": a["file"], "case_id": a["case_id"], "graph_file": b["file"],
                             "graph_case_id": b["case_id"], "cosine": round(float(best[i]), 4),
                             "hamming": hamming(ha, hb), "space": e})
    return pd.DataFrame(rows, columns=["file", "case_id", "graph_file", "graph_case_id", "cosine", "hamming",
                                       "space"]).drop_duplicates("file")


def _informative(h) -> bool:
    """A flat or plain-gradient picture hashes to (nearly) all zeros or ones and would match every other
    one; such pictures carry nothing to retrieve, so they are not counted as duplicates."""
    return h is not None and 8 <= bin(h).count("1") <= 56


# ---------------------------------------------------------------------------
# Leak check prompts
# ---------------------------------------------------------------------------
def leak_prompt(diagnosis: str, aliases, sentences: list[tuple[int, str]], captions: list[tuple[int, str]]) -> str:
    lines = [f"Withheld diagnosis: {diagnosis}"]
    if aliases:
        lines.append("Abbreviations of it: " + ", ".join(a.upper() for a in sorted(aliases)))
    lines += ["", "Case text:"] + [f"[S{i}] {t}" for i, t in sentences]
    if captions:
        lines += ["", "Figure captions:"] + [f"[C{i}] {t}" for i, t in captions]
    return "\n".join(lines)


def profile_for(final_diagnosis: str, primary_site, case_text: str) -> dict:
    return diagnosis_profile(final_diagnosis, primary_site, case_text)
