"""Canonical names for immunohistochemistry / ISH markers.

canonical_marker("cytokeratin 7") -> "CK7"; ("MIB-1") -> "Ki-67"; ("S-100 protein") -> "S100".
Synonyms live in resources/marker_synonyms.json (key: lower-case alphanumerics and '/',
value: canonical name) and can be extended without code changes. CD and CK numbers are
handled by pattern. Anything unknown keeps its cleaned original spelling.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

RESOURCES = Path(__file__).resolve().parent / "resources"
_GREEK = {"β": "beta", "α": "alpha", "κ": "kappa", "λ": "lambda", "γ": "gamma", "δ": "delta", "–": "-", "—": "-"}
_TRAILING = re.compile(
    r"\b(immuno)?(staining|stain|stained|stains|expression|expressed|protein|antibody|antibodies|immunoreactivity|"
    r"reactivity|positivity|negativity|immunohistochemistry|ihc|labell?ing|index)\b\.?$", re.I)
_RESULTS = {"positive", "negative", "equivocal", "not_stated"}


@lru_cache(maxsize=1)
def synonyms() -> dict[str, str]:
    return json.loads((RESOURCES / "marker_synonyms.json").read_text(encoding="utf-8"))


_LEADING = re.compile(
    r"^(loss of|lost|retained|retention of|absence of|absent|expression of|positive for|negative for|"
    r"positivity for|staining for|immunostaining for|stained for|immunoreactivity for|reactive for|"
    r"polyclonal|monoclonal|rabbit|mouse|cytoplasmic|nuclear|membranous|membrane|surface|intracytoplasmic)\s+", re.I)


def clean_marker(raw: str) -> str:
    s = str(raw or "").strip()
    no_paren = re.sub(r"\s*\([^)]*\)|\s*\[[^\]]*\]", "", s).strip()   # "PD-L1 (22C3)", "MGG [May-Grunwald]"
    s = no_paren or s
    s = re.sub(r"\s*[\[(][^\])]*$", "", s).strip() or s                  # unclosed bracket at the end
    s = re.sub(r"(?i)[\s-]*\b(?:by\s+)?(?:[fcs]?ish|in[\s-]situ[\s-]hybridi[sz]ation)\b[\s-]*", " ", s).strip()
    s = s.strip("\"'()[]{}.,;:")
    prev = None
    while prev != s:
        prev = s
        s = _LEADING.sub("", s).strip()
    for g, r in _GREEK.items():
        s = s.replace(g, r)
    prev = None
    while prev != s:
        prev = s
        s = _TRAILING.sub("", s).strip(" -,;:")
    s = re.sub(r"[+\-]\s*$", "", s).strip() if re.search(r"[A-Za-z0-9][+]$", s) else s
    return s


def marker_key(s: str) -> str:
    return re.sub(r"[^a-z0-9/]", "", s.lower())


# Histochemical (special) stains: not antibodies, but their results ("PAS positive") are evidence too.
HISTOCHEMICAL = {
    "PAS": ["pas", "periodicacidschiff", "periodicacidschiffs", "periodicacid"],
    "PAS-D": ["pasd", "pasdiastase", "diastasepas", "dpas", "pasafterdiastase", "diastaseresistantpas"],
    "PASM": ["pasm", "periodicacidsilvermethenamine", "periodicacidmethenaminesilver", "jones", "jonessilver",
             "jonesmethenaminesilver"],
    "GMS": ["gms", "grocott", "grocotts", "grocottmethenaminesilver", "grocottgomorimethenaminesilver",
            "methenaminesilver", "gomorimethenaminesilver", "gomorigrocott", "gomorigrocotts", "grocottgomori",
            "gomori", "methanaminesilver", "grocottsmethenaminesilver"],
    "silver stain": ["silver", "silverstain"],
    "Congo red": ["congored", "congo"],
    "Masson trichrome": ["massontrichrome", "massonstrichrome", "masson", "trichrome", "massontrichromestain"],
    "Giemsa": ["giemsa"],
    "MGG": ["mgg", "maygrunwaldgiemsa", "maygrünwaldgiemsa", "maygruenwaldgiemsa"],
    "Wright-Giemsa": ["wright", "wrightgiemsa", "wrights"],
    "Diff-Quik": ["diffquik", "diffquick"],
    "Gram": ["gram", "gramstain"],
    "AFB stain": ["ziehlneelsen", "ziehl", "zn", "znstain", "afb", "acidfast", "acidfastbacilli", "acidfastbacillus", "fite",
                  "fitefaraco", "kinyoun", "auraminerhodamine", "auramine"],
    "reticulin": ["reticulin", "gordonsweet"],
    "Perls iron": ["perls", "perlsprussianblue", "prussianblue", "iron", "ironstain"],
    "mucicarmine": ["mucicarmine", "mayermucicarmine"],
    "alcian blue": ["alcianblue", "alcian", "alcianbluepas", "abpas"],
    "EVG": ["evg", "elasticvangieson", "verhoeffvangieson", "vangieson", "elastic", "elasticastain", "verhoeff"],
    "toluidine blue": ["toluidineblue"],
    "Fontana-Masson": ["fontanamasson", "fontana"],
    "von Kossa": ["vonkossa"],
    "oil red O": ["oilredo"],
    "Warthin-Starry": ["warthinstarry"],
    "crystal violet": ["crystalviolet", "methylviolet"],
    "Sudan black": ["sudanblack", "sudanblackb"],
    "PTAH": ["ptah"],
    "Papanicolaou": ["papanicolaou", "pap"],
    "H&E": ["he", "h&e", "hande", "hematoxylineosin", "haematoxylineosin", "hematoxylinandeosin",
            "haematoxylinandeosin"],
    "Feulgen": ["feulgen"],
    "Luxol fast blue": ["luxolfastblue", "lfb"],
    "cresyl violet": ["cresylviolet", "nissl"],
}
_HISTO_KEY = {k: canon for canon, keys in HISTOCHEMICAL.items() for k in keys}
HISTOCHEMICAL_NAMES = set(HISTOCHEMICAL)
_DISEASE = re.compile(
    r"carcinoma|sarcoma|lymphoma|leukemia|leukaemia|melanoma|blastoma|adenoma|neoplasm|cancer|metasta|"
    r"tumou?r|cyst|disease|syndrome|infection|itis\b|osis\b|granuloma|necrosis|hyperplasia|dysplasia|"
    r"fibrosis|inflammation|\bcells?$|\btissues?\b|\bnuclei\b|\bcytoplasm|\bstroma\b|\bbiops|\bspecimens?\b|"
    r"\w{3,}omas?\b|\w{3,}iasis\b|\bcocci\b|\bbacill|\bhyphae\b|\byeasts?\b|\borganisms?\b", re.I)


_STAIN_FIRST = re.compile(r"(?i)^(?:modified\s+)?(gram|giemsa|grocott|gomori|congo|ziehl|masson|perls|alcian|"
                         r"mucicarmine|reticulin|trichrome|toluidine|fontana|warthin|acid-fast|afb)\b")


def histochemical_name(raw: str) -> str | None:
    key = marker_key(clean_marker(raw)).replace("&", "")
    key2 = marker_key(re.sub(r"(?i)\b(special )?stain(ing|ed|s)?\b", "", clean_marker(raw)))
    hit = _HISTO_KEY.get(marker_key(clean_marker(raw))) or _HISTO_KEY.get(key) or _HISTO_KEY.get(key2)
    if hit:
        return hit
    m = _STAIN_FIRST.match(str(raw or "").strip())         # "gram-positive cocci", "Gomori-Grocott's"
    if m:
        rest = marker_key(re.split(r"[\s,;(]", re.sub(r"(?i)^modified\s+", "", str(raw).strip()))[0])
        return _HISTO_KEY.get(rest) or _HISTO_KEY.get(marker_key(m.group(1)))
    return None


_MOLECULAR = re.compile(
    r"mutat|mutant|fusion|co-?deletion|deletion|rearrang|amplific|translocat|methylat|wild[\s-]?type|"
    r"\bt\(\d|\bdel\(|\binv\(|::|polymorphism|\bvariant\b|\bigh\b|\btcr\b|clonality|\bgene\b", re.I)
_MOLECULAR_QUOTE = re.compile(r"mutat|sequenc|\bpcr\b|\bdna\b|amplif|wild[\s-]?type|fusion|rearrang|methylat|"
                              r"\bngs\b|copy number|codon|exon\s?\d", re.I)
_IHC_QUOTE = re.compile(r"immuno|stain|\bihc\b|express|reactiv|positiv|negativ", re.I)
_ISH = re.compile(r"\bish\b|in situ|\bfish\b|\bcish\b|\bsish\b|hybridi[sz]ation|\bprobe\b|\bbac\b|"
                  r"break-?apart|\bclone rp", re.I)


def marker_type(raw: str, canonical: str, quote: str = "") -> str:
    """ihc, histochemical, ish or molecular (from the name, or from a quote such as "KRAS mutation")."""
    if canonical in HISTOCHEMICAL_NAMES:
        return "histochemical"
    low = str(raw).lower()
    if canonical == "EBER" or _ISH.search(low) or _ISH.search(str(quote or "")):
        return "ish"
    if canonical in {"IDH1 R132H", "BRAF V600E", "H3 K27M"} and not _MOLECULAR_QUOTE.search(str(quote or "")):
        return "ihc"                                           # mutation-specific antibodies
    if _MOLECULAR.search(low):
        return "molecular"
    q = str(quote or "")
    if _MOLECULAR_QUOTE.search(q) and not re.search(r"immuno|stain|\bihc\b", q, re.I):
        return "molecular"
    return "ihc"


_PLACEHOLDER = {"notstated", "none", "null", "na", "n/a", "unknown", "positive", "negative", "equivocal", "nil",
                "other", "others", "various", "multiple", "all", "cd"}
_GENERIC = re.compile(
    r"^(?:direct\s+|indirect\s+)?(?:immuno)?(?:fluorescence|histochemistry|histochemical|staining|stain|stains|ihc|if|"
    r"dif|iif|ish|antibody|antibodies|"
    r"antigen|antigens|markers?|panel|immunophenotype|immunoprofile)$|\bmarkers\b|\bpanel\b", re.I)


@lru_cache(maxsize=1)
def known_markers() -> frozenset:
    """Canonical names in the synonym list: never rejected (ALK is not a lymphoma, HBsAg is not hepatitis)."""
    return frozenset(synonyms().values())


def implausible_marker(raw: str, canonical: str, mtype: str = "ihc") -> str | None:
    """Reason to reject an extracted 'marker' that is really a diagnosis, a structure or a sentence."""
    if canonical in HISTOCHEMICAL_NAMES or canonical in known_markers():
        return None
    if marker_key(canonical) in _PLACEHOLDER or marker_key(raw) in _PLACEHOLDER:
        return "empty_name"
    if len(marker_key(canonical)) < 2:
        return "too_short"
    if _GENERIC.search(canonical.strip()):
        return "generic_name"
    words, chars = (9, 90) if mtype in ("molecular", "ish") else (5, 60)   # "L858R mutation in EGFR exon 21"
    if len(canonical.split()) > words or len(canonical) > chars:
        return "too_long"
    if _DISEASE.search(canonical) and not re.search(r"\d", canonical):
        return "looks_like_diagnosis_or_structure"
    return None


_ANTI = re.compile(r"(?:^|\s|\b(?:ig[gamde]\d?)\s*)(?:anti|ant)(?!i?gen|i?bod)[\s-]?(?=[a-z0-9])|autoantibod|antinuclear|"
                   r"\bana\b|\banca\b|anticoagulant|cardiolipin|glycoprotein[\s-]?i\b", re.I)
_SEROLOGY = re.compile(r"\bserum\b|\bsera\b|\bplasma (?:level|free|concentration)|\belisa\b|"
                       r"enzyme-linked immunosorbent|immunoassay|\btit(?:er|re)s?\b|"
                       r"\b(?:k?iu|u|ng|pg|mg|ug|nmol|umol|mmol)/(?:ml|l|dl|24 ?h)\b|seropositiv|seronegativ|"
                       r"\bserolog|blood test|western blot|immunoblot|\burin\w*|24[\s-]?h(?:ou)?r|"
                       r"\bcsf\b|cerebrospinal fluid", re.I)
_LAB_NAMES = re.compile(r"metanephrin|vanillylmandel|catecholamin|homovanill|\b5-?hiaa\b|aldosteron|renin|cortisol|"
                        r"\bacth\b|parathyroid hormone|\bpth\b|creatinin|cyfra|\bkl-?6\b|procalcitonin", re.I)


def serology_test(raw: str, quote: str = "", context: str = "") -> bool:
    """True for blood, serum, urine or CSF tests (autoantibodies, ELISA, serum or urine levels), which are
    not tissue markers.

    Lab analytes (metanephrines, VMA, CYFRA 21-1 ...) always count. An 'anti-' name counts when the
    antigen after it is not a known tissue marker, or the quote or its sentence reads like a lab test;
    any other name only when the quote itself does."""
    name = str(raw or "")
    if _LAB_NAMES.search(name):
        return True
    if _ANTI.search(name):
        rest = re.sub(r"(?i)\bantibod(?:y|ies)\b|\b(?:ig[gamde]\d?\s+)?(?:anti|ant)(?!i?gen)[\s-]?", " ", name).strip()
        known = rest and (marker_key(rest) in synonyms() or re.fullmatch(r"(?i)c[dk]\s?-?\d+[a-z]?", rest))
        return not known or bool(_SEROLOGY.search(f"{quote} {context}"))
    return bool(_SEROLOGY.search(str(quote or "")))


_CYTOGENETIC = re.compile(r"^\s*(?:t|del|inv|der|dup|ins|i|add)\(\s*[\dXYpq;:.,\s-]+\)(?:\s*\(\s*[\dpq;:.,\s-]+\))?",
                          re.I)


def _known_name(text: str) -> str | None:
    """Canonical name if `text` is a known marker (synonym list, CD or CK number), else None."""
    key = marker_key(clean_marker(text))
    syn = synonyms()
    for k in (key, key[:-1] if key.endswith("s") else None):      # "estrogen receptors"
        if k and k in syn:
            return syn[k]
    if re.fullmatch(r"cd\d+[a-z]?", key):
        return "CD" + key[2:]
    return None


def canonical_marker(raw: str) -> str:
    if _CYTOGENETIC.match(str(raw or "")):                      # t(11;22)(q24;q12): keep the notation
        return re.sub(r"\s+", "", str(raw).strip())
    s = clean_marker(raw)
    if not s:
        return ""
    histo = histochemical_name(raw)
    if histo:
        return histo
    key = marker_key(s)
    syn = synonyms()
    if key in syn:
        return syn[key]
    known = _known_name(s)
    if known:
        return known
    for inner in re.findall(r"\(([^()]{1,25})\)", str(raw or "")):   # "anaplastic lymphoma kinase (ALK)"
        known = _known_name(inner)
        if known:
            return known
    m = re.fullmatch(r"cd(\d+)([a-z]?)", key)
    if m:
        return f"CD{m.group(1)}{m.group(2)}"
    m = re.fullmatch(r"(?i)(?:ck|cytokeratins?|keratins?)[\s-]*(\d+)((?:\s*[/,-]\s*\d+)*)", s.strip())
    if m:                                    # CK-20 -> CK20; cytokeratin 7-8-18-19 -> CK7/8/18/19
        rest = re.findall(r"\d+", m.group(2))
        return "CK" + "/".join([m.group(1), *rest])
    m = re.fullmatch(r"(?:ck|cytokeratin|keratin)(\d+(?:/\d+)?)", key)
    if m:
        return f"CK{m.group(1)}"
    return s


def normalize_result(value) -> str:
    v = str(value or "").strip().lower().replace(" ", "_")
    aliases = {"pos": "positive", "+": "positive", "neg": "negative", "-": "negative", "weak": "equivocal",
               "focal": "positive", "retained": "positive", "lost": "negative", "loss": "negative",
               "notstated": "not_stated", "none": "not_stated", "": "not_stated"}
    v = aliases.get(v, v)
    return v if v in _RESULTS else "not_stated"
