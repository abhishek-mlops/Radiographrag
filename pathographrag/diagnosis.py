"""Which sentences of a case name its final diagnosis.

The benchmark turns a case into a question by hiding the sentences that give the answer away. The
model's own list (diagnosis_sentences) both over-reaches (it also tags sentences that only give the
evidence: marker results, imaging, margins) and can miss some (an abbreviation such as "SRC gastric
tumour"). So the model's list is checked lexically against the diagnosis:

- a tagged sentence is kept if it contains any distinctive word of the diagnosis, or an abbreviation
  of it; otherwise it is evidence and stays visible;
- every other sentence that names the diagnosis (an abbreviation of it, or enough of the distinctive
  words of one of its parts, including its head noun) is added, so a mention the model missed is
  masked too.

Abbreviations come from
- the diagnosis itself: "(KHE)", or a word written in capitals ("coexistence of COF with a DC");
- its initials, three letters or more (TTP, PCOC; SCC for anal squamous cell carcinoma);
- definitions in the text, either "long form (SF)" or "SF (long form)", found with the Schwartz-Hearst
  algorithm; an abbreviation of a more specific form also counts ("intrahepatic cholangiocarcinoma
  (ICC)" for cholangiocarcinoma);
- a small lexicon of common disease abbreviations used without definition (HCC, MM, HLH, AIP, TB ...).
They are matched only when written with capitals, and never when they are a marker name (ER, SMA) or a
common clinical abbreviation (CT, MRI).

Words are compared after lower-casing, removing accents (Schönlein = Schonlein), British/American
folding (tumour/tumor, haemangioma/hemangioma) and removing plural -s. Organism and disease forms count
as one word (Leishmania ~ leishmaniasis), so do long words one typo apart (angiomyoiipoma), and
"P. marneffei" counts as Penicillium marneffei. The site of the lesion is not a distinctive word.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_CHARS = str.maketrans({"−": "-", "–": "-", "—": "-", "‐": "-", "‑": "-", " ": " ",
                        "ß": "ss", "ø": "o", "æ": "ae", "œ": "oe"})
STOP = {"the", "a", "an", "of", "and", "or", "with", "without", "in", "on", "at", "to", "for", "by", "from", "as",
        "into", "its", "is", "was", "nos", "not", "otherwise", "specified", "versus", "vs", "who"}
GENERIC = {"cell", "tumor", "lesion", "mass", "disease", "syndrome", "neoplasm", "type", "grade", "stage", "left",
           "right", "bilateral", "unilateral", "primary", "secondary", "benign", "malignant", "case", "patient",
           "associated", "related", "like", "due", "induced", "multiple", "high", "low", "well", "poorly",
           "moderately", "differentiated", "upper", "lower", "middle", "posterior", "anterior", "lateral", "medial",
           "superior", "inferior", "rare", "variant", "subtype", "form", "pattern", "focal", "diffuse", "invasive",
           "infection", "infestation", "colonization", "involvement", "probable", "possible", "suspected",
           "metastatic", "recurrent", "advanced", "disseminated", "classic", "classical", "conventional",
           "localized", "localised", "unresectable", "resectable", "inoperable", "locally"}
# Course and stage words: not kept even beside a broad head ("metastatic lung adenocarcinoma" is named by
# "lung adenocarcinoma")
GRADE_WORDS = {"poorly", "well", "moderately", "differentiated", "high", "low", "intermediate", "grade"}
STAGE_WORDS = {"metastatic", "recurrent", "advanced", "disseminated", "primary", "secondary", "localized",
               "localised", "invasive", "classic", "classical", "conventional", "unresectable", "resectable",
               "inoperable", "locally"}
# A part whose only distinctive word is one of these keeps its modifiers ("poorly differentiated thyroid
# carcinoma" must not match every sentence that says "carcinoma").
BROAD_HEADS = {"carcinoma", "adenocarcinoma", "sarcoma", "lymphoma", "leukemia", "cancer", "neoplasm", "tumor",
               "cyst", "metastasis", "metastase", "infection", "inflammation", "lesion", "mass"}


def fold(text) -> str:
    """Lower-case, unify dashes and remove accents."""
    s = unicodedata.normalize("NFKD", str(text or "").translate(_CHARS))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def norm_token(t: str) -> str:
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "is", "us")):
        t = t[:-1]
    if len(t) > 4:
        t = t.replace("ae", "e").replace("oe", "e")
    if t.endswith("our") and len(t) > 4:
        t = t[:-3] + "or"
    return t


def tokens(text) -> list[str]:
    return [norm_token(t) for t in re.findall(r"[a-z0-9]+", fold(text)) if len(t) > 1 and not t.isdigit()]


def content_tokens(text) -> list[str]:
    return list(dict.fromkeys(t for t in tokens(text) if t not in STOP and t not in GENERIC))


# ---------------------------------------------------------------------------
# Abbreviations defined in the text: Schwartz & Hearst (2003)
# ---------------------------------------------------------------------------
_PAIR = re.compile(r"((?:[\w'-]+\s+){0,9}[\w'-]+)\s*\(\s*([A-Za-z][A-Za-z0-9-]{1,9})\s*[),;]")
_PAIR_REV = re.compile(r"\b([A-Za-z][A-Za-z0-9-]{1,9})\s*\(\s*([A-Za-z][^()]{3,90}?)\s*[);]")


def long_form(short: str, candidate: str) -> str | None:
    """Shortest end of `candidate` whose characters contain those of `short` in order, the first one at
    the start of a word (Schwartz & Hearst's algorithm), or None."""
    s = [c.lower() for c in short if c.isalnum()]
    lf = candidate.lower()
    si, li = len(s) - 1, len(lf) - 1
    while si >= 0:
        c = s[si]
        while li >= 0 and (lf[li] != c or (si == 0 and li > 0 and lf[li - 1].isalnum())):
            li -= 1
        if li < 0:
            return None
        si, li = si - 1, li - 1
    res = candidate[li + 1:].strip()
    n_words = len(res.split())
    if n_words < 1 or n_words > min(len(s) + 5, 2 * len(s)) or res.lower() == short.lower():
        return None
    return res


def abbreviations(text: str) -> list[tuple[str, str]]:
    """(short form, long form) pairs written as 'long form (SF)' or 'SF (long form)'.
    Short forms need two capital letters."""
    out = []
    text = str(text or "")
    for m in _PAIR.finditer(text):
        short = m.group(2)
        if sum(c.isupper() for c in short) >= 2:
            lf = long_form(short, m.group(1))
            if lf:
                out.append((short, lf))
    for m in _PAIR_REV.finditer(text):
        short, inside = m.group(1), m.group(2).strip()
        if sum(c.isupper() for c in short) >= 2 and sum(c.isupper() for c in inside) < len(inside) / 2:
            lf = long_form(short, inside)
            if lf and len(lf) >= 0.6 * len(inside):
                out.append((short, lf))
    return out


# Common disease abbreviations often used without a definition: abbreviation -> word sets, any of which
# the diagnosis must contain (normalised words; see tokens()).
LEXICON = {
    "hcc": [("hepatocellular", "carcinoma")], "icc": [("cholangiocarcinoma",)], "cca": [("cholangiocarcinoma",)],
    "rcc": [("renal", "carcinoma")], "ccrcc": [("clear", "renal", "carcinoma")],
    "nsclc": [("non", "small", "lung")], "dlbcl": [("diffuse", "large", "lymphoma")],
    "cll": [("chronic", "lymphocytic", "leukemia")], "aml": [("acute", "myeloid", "leukemia")],
    "all": [("acute", "lymphoblastic", "leukemia")], "cml": [("chronic", "myeloid", "leukemia")],
    "mm": [("multiple", "myeloma")], "gbm": [("glioblastoma",)], "lch": [("langerhans", "histiocytosis")],
    "hlh": [("hemophagocytic", "lymphohistiocytosis"), ("hemophagocytic", "syndrome")],
    "sle": [("systemic", "lupus")], "ra": [("rheumatoid", "arthritis")], "uc": [("ulcerative", "colitis")],
    "ibd": [("inflammatory", "bowel")], "ptc": [("papillary", "thyroid", "carcinoma")],
    "ftc": [("follicular", "thyroid", "carcinoma")], "mtc": [("medullary", "thyroid", "carcinoma")],
    "atc": [("anaplastic", "thyroid", "carcinoma")], "pdac": [("pancreatic", "ductal", "adenocarcinoma")],
    "gist": [("gastrointestinal", "stromal")], "net": [("neuroendocrine", "tumor")],
    "nec": [("neuroendocrine", "carcinoma")], "scc": [("squamous", "carcinoma")], "bcc": [("basal", "carcinoma")],
    "al": [("amyloidosis",)], "aa": [("amyloidosis",)],
    "tb": [("tuberculosis",), ("tuberculous",)], "mtb": [("tuberculosis",), ("tuberculous",)],
    "mtbc": [("tuberculosis",), ("tuberculous",)], "hsp": [("henoch", "purpura")],
    "tbm": [("tuberculosis", "meningitis"), ("tuberculous", "meningitis"), ("tb", "meningitis")],
    "att": [("tuberculosis",), ("tuberculous",)], "akt": [("tuberculosis",), ("tuberculous",)],
    "te": [("toxoplasmosis",)],
    "ehe": [("epithelioid", "hemangioendothelioma")], "lms": [("leiomyosarcoma",)], "rms": [("rhabdomyosarcoma",)],
    "mpnst": [("peripheral", "nerve", "sheath")], "sft": [("solitary", "fibrous")], "dfsp": [("dermatofibrosarcoma",)],
    "ups": [("undifferentiated", "pleomorphic", "sarcoma")], "mfh": [("fibrous", "histiocytoma")],
    "hl": [("hodgkin", "lymphoma")], "nhl": [("non", "hodgkin", "lymphoma")], "mzl": [("marginal", "zone", "lymphoma")],
    "mcl": [("mantle", "lymphoma")], "fl": [("follicular", "lymphoma")], "bl": [("burkitt", "lymphoma")],
    "aitl": [("angioimmunoblastic",)], "alcl": [("anaplastic", "large", "lymphoma")],
    "pcnsl": [("central", "nervous", "lymphoma")], "mds": [("myelodysplastic",)], "cmml": [("chronic", "myelomonocytic")],
    "aip": [("autoimmune", "pancreatitis")], "psc": [("primary", "sclerosing", "cholangitis")],
    "pbc": [("primary", "biliary")], "nash": [("steatohepatitis",)], "fsgs": [("segmental", "glomerulosclerosis")],
    "mn": [("membranous", "nephropathy")], "igan": [("iga", "nephropathy")], "tma": [("thrombotic", "microangiopathy")],
    "ttp": [("thrombotic", "thrombocytopenic")], "hus": [("hemolytic", "uremic")],
    "gpa": [("granulomatosis", "polyangiitis"), ("wegener", "granulomatosis")],
    "egpa": [("eosinophilic", "granulomatosis"), ("churg", "strauss")], "pan": [("polyarteritis", "nodosa")],
    "labd": [("linear", "iga", "bullous")], "pv": [("pemphigus", "vulgaris")], "dh": [("dermatitis", "herpetiformis")],
    "ten": [("toxic", "epidermal", "necrolysis")], "sjs": [("stevens", "johnson")], "bhd": [("birt", "hogg")],
    "tsc": [("tuberous", "sclerosis")], "vhl": [("hippel", "lindau")], "mctd": [("mixed", "connective", "tissue")],
    "ssc": [("systemic", "sclerosis")], "ms": [("multiple", "sclerosis")], "als": [("amyotrophic", "lateral")],
    "cjd": [("creutzfeldt", "jakob")], "pml": [("progressive", "multifocal", "leukoencephalopathy")],
    "rdd": [("rosai", "dorfman")], "ecd": [("erdheim", "chester")], "jxg": [("juvenile", "xanthogranuloma")],
    "kfd": [("kikuchi",)], "okc": [("odontogenic", "keratocyst")], "abc": [("aneurysmal", "bone", "cyst")],
    "gct": [("giant", "cell", "tumor"), ("granulosa", "tumor"), ("germ", "tumor")], "yst": [("yolk", "sac")],
    "dsrct": [("desmoplastic", "small", "round")], "pnet": [("primitive", "neuroectodermal")],
    "atrt": [("atypical", "teratoid")], "pxa": [("pleomorphic", "xanthoastrocytoma")],
    "dnet": [("dysembryoplastic",)], "cin": [("cervical", "intraepithelial")], "vin": [("vulvar", "intraepithelial")],
    "dcis": [("ductal", "carcinoma", "situ")], "lcis": [("lobular", "carcinoma", "situ")],
    "idc": [("invasive", "ductal", "carcinoma"), ("infiltrating", "ductal")],
    "ilc": [("invasive", "lobular"), ("infiltrating", "lobular")], "tnbc": [("triple", "negative")],
    "hgsc": [("high", "grade", "serous")], "lgsc": [("low", "grade", "serous")], "pash": [("pseudoangiomatous",)],
    "crc": [("colorectal",)], "mcc": [("merkel",)], "afx": [("atypical", "fibroxanthoma")],
    "ks": [("kaposi", "sarcoma")], "khe": [("kaposiform", "hemangioendothelioma")],
    "avm": [("arteriovenous", "malformation")], "pcp": [("pneumocystis",)], "lelc": [("lymphoepithelioma",)],
    "aih": [("autoimmune", "hepatitis")], "pg": [("pyoderma", "gangrenosum")], "hs": [("hidradenitis",)],
    "dlbl": [("diffuse", "large", "lymphoma")], "hpt": [("hyperparathyroidism",)],
}
# Long forms for linking a diagnosis given only as an abbreviation ("GIST", "clear cell RCC").
ABBR_EXPANSION = {
    "gist": "gastrointestinal stromal tumor", "dlbcl": "diffuse large B-cell lymphoma",
    "dlbl": "diffuse large B-cell lymphoma", "lch": "Langerhans cell histiocytosis", "rdd": "Rosai-Dorfman disease",
    "dfsp": "dermatofibrosarcoma protuberans", "imt": "inflammatory myofibroblastic tumor",
    "rcc": "renal cell carcinoma", "ccrcc": "clear cell renal cell carcinoma", "hcc": "hepatocellular carcinoma",
    "icc": "intrahepatic cholangiocarcinoma", "scc": "squamous cell carcinoma", "bcc": "basal cell carcinoma",
    "ptc": "papillary thyroid carcinoma", "mtc": "medullary thyroid carcinoma", "atc": "anaplastic thyroid carcinoma",
    "ftc": "follicular thyroid carcinoma", "nsclc": "non-small cell lung carcinoma", "sclc": "small cell lung carcinoma",
    "aml": "acute myeloid leukemia", "cll": "chronic lymphocytic leukemia", "cml": "chronic myeloid leukemia",
    "mm": "multiple myeloma", "gbm": "glioblastoma", "sle": "systemic lupus erythematosus", "uc": "ulcerative colitis",
    "ibd": "inflammatory bowel diseases", "tb": "tuberculosis", "hsp": "IgA vasculitis",
    "ehe": "epithelioid hemangioendothelioma", "lms": "leiomyosarcoma", "rms": "rhabdomyosarcoma",
    "mpnst": "malignant peripheral nerve sheath tumor", "sft": "solitary fibrous tumor",
    "ups": "undifferentiated pleomorphic sarcoma", "mfh": "malignant fibrous histiocytoma", "hl": "Hodgkin disease",
    "nhl": "non-Hodgkin lymphoma", "mcl": "mantle cell lymphoma", "alcl": "anaplastic large cell lymphoma",
    "pcnsl": "primary central nervous system lymphoma", "mds": "myelodysplastic syndromes",
    "cmml": "chronic myelomonocytic leukemia", "aip": "autoimmune pancreatitis", "psc": "primary sclerosing cholangitis",
    "pbc": "primary biliary cholangitis", "fsgs": "focal segmental glomerulosclerosis",
    "ttp": "thrombotic thrombocytopenic purpura", "hus": "hemolytic uremic syndrome",
    "gpa": "granulomatosis with polyangiitis", "egpa": "eosinophilic granulomatosis with polyangiitis",
    "labd": "linear IgA bullous dermatosis", "ten": "toxic epidermal necrolysis", "sjs": "Stevens-Johnson syndrome",
    "bhd": "Birt-Hogg-Dube syndrome", "tsc": "tuberous sclerosis", "vhl": "von Hippel-Lindau disease",
    "mctd": "mixed connective tissue disease", "als": "amyotrophic lateral sclerosis",
    "pml": "progressive multifocal leukoencephalopathy", "ecd": "Erdheim-Chester disease",
    "jxg": "juvenile xanthogranuloma", "okc": "odontogenic keratocyst", "abc": "aneurysmal bone cyst",
    "yst": "yolk sac tumor", "dsrct": "desmoplastic small round cell tumor", "atrt": "atypical teratoid rhabdoid tumor",
    "pxa": "pleomorphic xanthoastrocytoma", "dcis": "ductal carcinoma in situ", "lcis": "lobular carcinoma in situ",
    "idc": "invasive ductal carcinoma", "ilc": "invasive lobular carcinoma", "pash": "pseudoangiomatous stromal hyperplasia",
    "crc": "colorectal carcinoma", "mcc": "Merkel cell carcinoma", "afx": "atypical fibroxanthoma", "ks": "Kaposi sarcoma",
    "khe": "kaposiform hemangioendothelioma", "avm": "arteriovenous malformation", "lelc": "lymphoepithelioma-like carcinoma",
    "aih": "autoimmune hepatitis", "hlh": "hemophagocytic lymphohistiocytosis", "mcd": "multicentric Castleman disease", "net": "neuroendocrine tumor",
    "nec": "neuroendocrine carcinoma", "pdac": "pancreatic ductal adenocarcinoma", "cca": "cholangiocarcinoma",
    "nash": "non-alcoholic steatohepatitis", "pnet": "primitive neuroectodermal tumor", "tma": "thrombotic microangiopathy",
    "sts": "soft tissue sarcoma", "aitl": "angioimmunoblastic T-cell lymphoma",
}


def expand_abbreviations(text: str, local: dict | None = None) -> str:
    """Replace abbreviations by their long forms: first those the case text defines ({"GCT": "granulosa cell
    tumour"}), then common ones (ABBR_EXPANSION) when written in capitals or as the whole text."""
    text = str(text or "")
    whole = re.sub(r"[^a-z0-9]", "", text.lower())

    def one(w):
        if local and w in local:
            return local[w]
        k = re.sub(r"[^a-z0-9]", "", w.lower())
        if k in ABBR_EXPANSION and (sum(c.isupper() for c in w) >= 2 or k == whole):
            return ABBR_EXPANSION[k]
        return w

    def rep(m):
        w = m.group(0)
        out = one(w)
        if out == w and "-" in w:                     # "KSHV-MCD": the parts
            out = "-".join(one(x) for x in w.split("-"))
        return out
    return re.sub(r"\b[A-Za-z][A-Za-z0-9-]{1,9}\b", rep, text)


REQUIRED_HEADS = {"tumor", "neoplasm", "lesion"}       # "solitary fibrous tumour" needs "tumour" too
ABBR_STOP = {"ct", "mr", "mri", "us", "pet", "he", "ihc", "ish", "fish", "fna", "fnac", "ecg", "ekg", "eeg", "cbc",
             "wbc", "rbc", "icu", "iv", "im", "or", "bp", "hr", "rr", "pcr", "ngs", "dna", "rna", "cc", "pt", "ps",
             "na", "no", "hpf", "ldh", "crp", "esr", "alt", "ast", "ggt", "alp", "bun", "tsh", "hb", "hgb", "plt",
             "inr", "who", "et", "al", "ii", "iii", "iv", "vs", "ok", "cm", "ml", "kg", "dl", "er", "ed", "ap", "pa",
             "lv", "rv", "la", "ra", "dm", "htn", "ckd", "aki", "copd", "ent", "ob", "gyn", "md", "phd", "dr", "ncbi"}
_META = re.compile(r"^\s*(?:the\s+)?(?:(?:co-?existence|combination|association|concurrence|coincidence|collision|"
                   r"simultaneous occurrence|synchronous occurrence|concomitant occurrence)\s+of\s+|"
                   r"(?:co-?existing|co-?existent|concomitant|concurrent|synchronous|simultaneous)\s+)", re.I)
_CORE_SPLIT = re.compile(r"\b(?:of|with|in|including|involving|affecting|arising|secondary to|due to|caused by|"
                         r"complicated by|presenting as|following)\b", re.I)
_DISEASY = re.compile(r"(?:disease|syndrome|itis|osis|oma|emia|carcinoma|cancer|tumou?r|lymphoma|leuka?emia|"
                      r"neoplasm|infection|cyst|sarcoma|dysplasia|hyperplasia|pathy|plasia|morphoea|morphea|gout|lupus|"
                      r"pemphigus|pemphigoid|eczema|keloid|abscess|ulcer|polyp|nevus|naevus|hernia|fistula|malformation|"
                      r"aneurysm|infarct|dystrophy|atrophy|palsy|leukoplakia|lichen|erythema|urticaria|alopecia|vitiligo|"
                      r"wart|heterotopia|teratoma)s?\b", re.I)
_LATIN = re.compile(r"(?:us|um|ae|a|i)$")
_DERIV = re.compile(r"(?:a|us|um|ae|i|osis|oses|asis|iasis|atosis|atous|ic|al)?")
_SUFFIX = re.compile(r"(?:|ar|ous|osis|otic|ic|al|is|itis|itic|ia|ic|tic|ar|oid|oidal)")


def _one_edit(a: str, b: str) -> bool:
    """Levenshtein distance exactly 1."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1:]


def same_word(a: str, b: str) -> bool:
    """Equal; or a derived form (leishmania ~ leishmaniasis, histoplasma ~ histoplasmosis, neurofibroma ~
    neurofibromatosis; stems of at least 8 letters); or a typo in a long word (angiomyoiipoma)."""
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    stem = _LATIN.sub("", short)
    if len(stem) >= 8 and long_.startswith(stem) and bool(_DERIV.fullmatch(long_[len(stem):])):
        return True
    k = 0
    while k < len(short) and short[k] == long_[k]:
        k += 1
    for j in range(k, 7, -1):                         # tuberculosis ~ tubercular ~ tuberculous
        if _SUFFIX.fullmatch(short[j:]) and _SUFFIX.fullmatch(long_[j:]):
            return True
    return len(short) >= 9 and short[:3] == long_[:3] and _one_edit(a, b)


def _upper_words(text: str) -> set[str]:
    """Words with at least two capital letters (abbreviations), lower-cased without punctuation; GISTs -> gist."""
    out = set()
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*[A-Za-z0-9]", str(text or "").translate(_CHARS)):
        if w.endswith("s") and w[:-1].isupper():
            w = w[:-1]
        if sum(c.isupper() for c in w) >= 2:
            out.add(re.sub(r"[^a-z0-9]", "", w.lower()))
    return out


def _initialisms(core: str) -> set[str]:
    """PCOC for peripheral calcifying odontogenic cyst; SCC and ASCC for anal squamous cell carcinoma."""
    words = [w for w in re.findall(r"[A-Za-z]+", fold(core)) if w not in STOP]
    if len(words) < 2:
        return set()
    letters = "".join(w[0] for w in words)
    return {letters[i:] for i in range(len(letters) - 2)}     # three letters or more; PG, MM only if defined


@lru_cache(maxsize=1)
def _marker_keys() -> frozenset:
    from .markers import synonyms                     # marker names (ER, SMA, EMA, CGA ...) are never aliases
    syn = synonyms()
    return frozenset(syn) | {re.sub(r"[^a-z0-9]", "", v.lower()) for v in syn.values()}


def _bad_alias(key: str, explicit: bool = False) -> bool:
    if len(key) < 2 or key in ABBR_STOP or key in _marker_keys():
        return True
    return not explicit and (key in STOP or key in GENERIC)


_COEXIST = re.compile(r"\s+(?:combined with|coexisting with|co-existing with|concomitant with|concurrent with|"
                      r"together with|accompanied by|along with|in addition to|with concomitant|with coexisting|"
                      r"with concurrent)\s+", re.I)


def _all_abbreviations(text: str) -> bool:
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", str(text))
    return bool(words) and all(sum(c.isupper() for c in w) >= 2 for w in words)


def _split_parts(dx: str) -> list[str]:
    """Split a diagnosis into its parts at ';' and ',' and at 'and' / 'with' when both sides name a disease
    ("Alport syndrome and Wilson's disease"; not "lymphoma with MYC and BCL2 rearrangements")."""
    parts = []
    dx = _COEXIST.sub(";", str(dx))         # "AL amyloidosis ... combined with pulmonary adenocarcinoma"
    for p in re.split(r"[;,]", dx):
        pieces = re.split(r"\s+(?:and|&|plus|with)\s+", _META.sub("", p))
        if len(pieces) > 1 and all(_DISEASY.search(x) or _all_abbreviations(x) for x in pieces):
            parts += pieces
        else:
            parts.append(p)
    return [p for p in parts if p.strip()]


_CELL_HEADS = {"tumor", "tumour", "neoplasm", "lesion", "disease", "proliferation"}


def _component(core: str, site: set) -> dict | None:
    words = [t for t in content_tokens(core) if t not in site] or content_tokens(core)
    if not words:
        return None
    if len(words) == 1 and words[0] in BROAD_HEADS:            # keep modifiers and site of a broad head
        broad = [t for t in dict.fromkeys(tokens(core)) if t not in STOP and t not in {"cell", "type", "grade"}
                 and t not in STAGE_WORDS]
        if len([t for t in broad if t not in GRADE_WORDS]) > 1:   # "poorly differentiated thyroid carcinoma"
            words = broad
    toks = tokens(core)
    phrase = None
    if len(words) == 1 and len(toks) >= 3 and toks[-2] == "cell" and toks[-1] in _CELL_HEADS and words[0] == toks[-3]:
        words = [words[0], toks[-1]]          # "giant cell tumour": "giant cells" alone is a finding, not the name
        phrase = rf"\b{re.escape(words[0])}\W+cells?\W+(?:{'tumou?rs?' if words[1] == 'tumor' else re.escape(words[1])})"
    last = (tokens(core) or [None])[-1]
    out = {"words": words, "head": last if last in REQUIRED_HEADS else words[-1]}
    if phrase:
        out["phrase"] = phrase
    return out


def diagnosis_profile(final_diagnosis, primary_site, case_text: str) -> dict:
    """Parts of the diagnosis (distinctive words of the core, head noun), its abbreviations and binomials.

    The core of a part is the text before 'of', 'with', 'in' ... ("teratoma of the right ovary" -> teratoma);
    a leading "coexistence of" is skipped.
    """
    dx = str(final_diagnosis or "")
    site = set(tokens(primary_site))
    from .mesh import SITE_ADJECTIVES                          # "gastric" is a site word when the site is stomach
    site |= {adj for adj, organ in SITE_ADJECTIVES.items() if site & set(tokens(organ))}
    if site & _GUT:                                           # "malignant stromal tumour" in a gastric GIST
        site |= {"gastrointestinal"}
    comps, aliases, binomials = [], set(), set()
    explicit = set()
    cores_raw = " ".join(_CORE_SPLIT.split(_META.sub("", part), maxsplit=1)[0] for part in _split_parts(dx))
    for w in re.findall(r"\(\s*([A-Za-z][A-Za-z0-9\-]{1,9})\s*\)", cores_raw) + \
            re.findall(r"\b[A-Za-z0-9-]{2,10}\b", cores_raw):
        if sum(c.isupper() for c in w) >= 2 and not w.isdigit():
            explicit.add(re.sub(r"[^a-z0-9]", "", w.lower()))
            if w.endswith("s") and w[:-1].isupper():            # "BCs of the stomach": BC
                explicit.add(re.sub(r"[^a-z0-9]", "", w[:-1].lower()))
    for part in _split_parts(dx):
        bare = _META.sub("", re.sub(r"\([^)]*\)", " ", part))
        binomials |= {(g.lower(), norm_token(sp)) for g, sp in re.findall(r"\b([A-Z][a-z]{3,})\s+([a-z]{4,})\b", bare)
                      if _LATIN_GENUS.search(g) and _LATIN_SPECIES.search(sp) and sp not in GENERIC}
        binomials |= {(g.lower(), norm_token(sp)) for g, sp in re.findall(r"\b([A-Z])\.\s*([a-z]{4,})\b", bare)
                      if _LATIN_SPECIES.search(sp) and sp not in GENERIC}
        core = _CORE_SPLIT.split(bare, maxsplit=1)[0]
        if not content_tokens(core):
            core = bare
        c = _component(core, site)
        if c:
            comps.append(c)
            aliases |= _initialisms(core)
        spelled = expand_abbreviations(core)
        if spelled != core:                                    # "DLBCL": diffuse large B-cell lymphoma
            c2 = _component(spelled, site)
            if c2 and all(c2["words"] != x["words"] for x in comps):
                comps.append(c2)
    comps += _site_variants(comps)
    genus_only = set()
    for genera, species in _organisms(dx):                    # "hydatid cyst": Echinococcus (granulosus)
        for g in genera:
            binomials |= {(g, sp) for sp in species}           # "T. gondii" even without the full name
            if g != "mycobacterium":                           # nontuberculous mycobacteria are another disease
                genus_only.add(g)
                if not any(c["words"] == [g] for c in comps):
                    comps.append({"words": [g], "head": g})
    all_words = [w for c in comps for w in c["words"]]
    dx_tokens = set(tokens(dx))
    for abbr, options in LEXICON.items():
        if any(all(any(same_word(t, w) for w in dx_tokens) for t in opt) for opt in options):
            aliases.add(abbr)
    for short, lf in abbreviations(case_text):
        key = re.sub(r"[^a-z0-9]", "", short.lower())
        lt = [t for t in content_tokens(lf) if t not in site] or content_tokens(lf)
        if not lt:
            continue
        if any(same_word(key, w) for w in all_words) or key in explicit:   # the diagnosis is the abbreviation
            aliases.add(key)
            c = _component(lf, site)
            if c:
                comps.append(c)
            continue
        for c in comps:
            in_dx = sum(any(same_word(t, w) for w in c["words"]) for t in lt) / len(lt)
            in_lf = sum(any(same_word(w, t) for t in lt) for w in c["words"]) / len(c["words"])
            more_specific = in_lf == 1.0 and same_word(lt[-1], c["head"])      # ICC for cholangiocarcinoma
            if (in_dx >= 0.75 and in_lf >= 0.5) or more_specific:
                aliases.add(key)
    upper_only = {a for a in aliases if a in {"al", "aa"}}      # AL amyloidosis: matched only in capitals, never "et al."
    stated = upper_only & dx_tokens                            # "AL-type amyloidosis": the "AA-" stain stays visible
    aliases = {a for a in aliases if not _bad_alias(a)} | {a for a in explicit if not _bad_alias(a, explicit=True)}
    aliases |= stated or upper_only
    if stated:
        aliases -= {"al", "aa"} - stated
    for _, species in binomials:                              # "S. stercoralis pneumonia": stercoralis names it
        if species in dx_tokens and not any(c["words"] == [species] for c in comps):
            comps.append({"words": [species], "head": species})
    return {"components": comps, "aliases": aliases, "binomials": binomials, "genera": genus_only, "site": site,
            "dx_tokens": dx_tokens}


_GUT = {"stomach", "gastric", "duodenum", "duodenal", "jejunum", "ileum", "intestine", "intestinal", "colon",
        "colonic", "rectum", "rectal", "esophagus", "oesophagus", "bowel", "mesentery", "omentum", "peritoneum"}


# The organisms behind common infectious diagnoses: naming the organism names the diagnosis
_ORGANISMS = [
    (r"hydatid|echinococc", ["echinococcus"], ["granulosus", "multilocularis"]),
    (r"tubercul", ["mycobacterium"], ["tuberculosis", "bovis"]), (r"lepros|hansen", ["mycobacterium"], ["leprae"]),
    (r"mucormycosis|zygomycosis", ["rhizopus", "mucor", "lichtheimia", "rhizomucor", "mucorales", "mucoraceae"],
     ["arrhizus", "oryzae", "circinelloides", "indicus", "corymbifera"]),
    (r"meningit|meningococc", ["neisseria"], ["meningitidis"]),
    (r"aspergill", ["aspergillus"], ["fumigatus", "flavus", "niger", "terreus"]),
    (r"candid", ["candida"], ["albicans", "auris", "glabrata", "parapsilosis", "tropicalis", "krusei"]),
    (r"cryptococc", ["cryptococcus"], ["neoformans", "gattii"]), (r"histoplasm", ["histoplasma"], ["capsulatum"]),
    (r"coccidioid", ["coccidioides"], ["immitis", "posadasii"]),
    (r"\bblastomycosis", ["blastomyces"], ["dermatitidis", "gilchristii"]),
    (r"paracoccidioid", ["paracoccidioides"], ["brasiliensis"]),
    (r"talaromyc|penicilliosis", ["talaromyces", "penicillium"], ["marneffei"]),
    (r"sporotrich", ["sporothrix"], ["schenckii", "brasiliensis"]),
    (r"nocardi", ["nocardia"], ["asteroides", "farcinica", "nova", "brasiliensis", "cyriacigeorgica"]),
    (r"actinomyc", ["actinomyces"], ["israelii"]), (r"syphili", ["treponema"], ["pallidum"]),
    (r"toxoplasm", ["toxoplasma"], ["gondii"]),
    (r"leishmania", ["leishmania"], ["donovani", "infantum", "major", "tropica", "braziliensis"]),
    (r"schistosom", ["schistosoma"], ["mansoni", "haematobium", "japonicum"]),
    (r"strongyloid", ["strongyloides"], ["stercoralis"]), (r"cysticerc", ["taenia"], ["solium"]),
    (r"amoebi|amebi", ["entamoeba"], ["histolytica"]), (r"brucell", ["brucella"], ["melitensis", "abortus"]),
    (r"rhinosporid", ["rhinosporidium"], ["seeberi"]), (r"whipple", ["tropheryma"], ["whipplei"]),
    (r"bartonell|cat.scratch", ["bartonella"], ["henselae", "quintana"]), (r"\blyme\b", ["borrelia"], ["burgdorferi"]),
    (r"melioid", ["burkholderia"], ["pseudomallei"]), (r"chromoblastomyc", ["fonsecaea", "cladophialophora"], []),
    (r"dermatophyt|tinea\b|onychomycosis", ["trichophyton", "microsporum", "epidermophyton"],
     ["rubrum", "mentagrophytes", "tonsurans", "canis"]),
    (r"malaria", ["plasmodium"], ["falciparum", "vivax", "malariae", "ovale", "knowlesi"]),
]


def _organisms(dx: str) -> list[tuple[list[str], list[str]]]:
    low = fold(str(dx or ""))
    return [(genera, species) for pat, genera, species in _ORGANISMS if re.search(pat, low)]


# An organism's name, not "Langerhans cell" or "Wilson disease"
_LATIN_GENUS = re.compile(r"(?:us|um|ia|a|es|as|er|on|or|ix|is)$")
_LATIN_SPECIES = re.compile(r"(?:is|us|um|ae|i|a|ii|ens|ans|ata|ica|ensis|alis|oides|ella|ei|ium|ax|ex)$")


def _site_variants(comps: list[dict]) -> list[dict]:
    """The same part with an organ written as its adjective or back ("lung adenocarcinoma" ~ "pulmonary
    adenocarcinoma", "gastric lipoma" ~ "stomach lipoma")."""
    from .mesh import SITE_ADJECTIVES
    to_adj: dict[str, set] = {}
    for adj, organ in SITE_ADJECTIVES.items():
        if len(organ.split()) == 1:
            to_adj.setdefault(norm_token(organ), set()).add(norm_token(adj))
    to_organ = {a: o for o, adjs in to_adj.items() for a in adjs}
    to_organ.update({"cancer": "carcinoma"})                   # "breast carcinoma" names breast cancer
    to_adj.setdefault("carcinoma", set()).add("cancer")
    to_adj.setdefault("cancer", set()).add("adenocarcinoma")   # "sigmoid adenocarcinoma" for sigmoid colon cancer
    to_adj.setdefault("tumor", set()).add("neoplasm")          # "neuroendocrine neoplasm" for neuroendocrine tumour
    to_adj.setdefault("neoplasm", set()).add("tumor")
    out, seen = [], {(tuple(c["words"]), c["head"]) for c in comps}
    for c in comps:
        h = c["head"]
        if h not in c["words"]:                                # the head alone: "neuroendocrine neoplasm"
            for alt in to_adj.get(h, set()) | ({to_organ[h]} if h in to_organ else set()):
                if (tuple(c["words"]), alt) not in seen:
                    seen.add((tuple(c["words"]), alt))
                    out.append({**c, "head": alt})
        for i, w in enumerate(c["words"]):
            for alt in to_adj.get(w, set()) | ({to_organ[w]} if w in to_organ else set()):
                words = c["words"][:i] + [alt] + c["words"][i + 1:]
                head = alt if c["head"] == w else c["head"]
                if (tuple(words), head) not in seen:
                    seen.add((tuple(words), head))
                    out.append({"words": words, "head": head})
    return out


def _view(sentence: str, profile: dict) -> tuple[set, set]:
    words = set(tokens(sentence))
    for genus, species in profile["binomials"]:                # "P. marneffei" counts as Penicillium marneffei
        if re.search(rf"\b{genus[0]}\.\s*{re.escape(species)}", str(sentence), re.I):
            words |= {genus, species}
    return words, _upper_words(sentence)


def _has(word: str, words: set) -> bool:
    if word in words:
        return True
    if len(word) < 8:
        return False
    return any(w[:3] == word[:3] and abs(len(w) - len(word)) <= 6 and same_word(word, w) for w in words)


def _needed(n: int) -> int:
    """Distinctive words a sentence needs out of n: 1, 2, 2, then more than half."""
    return 1 if n == 1 else 2 if n <= 3 else n // 2 + 1


def names_diagnosis(sentence: str, profile: dict, view=None) -> bool:
    """Strict test: the sentence names the diagnosis (or one of its parts): an abbreviation of it, or
    enough of a part's distinctive words (1 of 1, 2 of 2 or 3, then more than half) including its head."""
    words, upper = view or _view(sentence, profile)
    if profile["aliases"] & upper:
        return True
    for c in profile["components"]:
        if c.get("phrase"):                   # named only as the phrase: "giant cell tumour"
            if re.search(c["phrase"], fold(str(sentence)), re.I):
                return True
            continue
        hits = sum(_has(w, words) for w in c["words"])
        if hits >= _needed(len(c["words"])) and _has(c["head"], words):
            return True
    return False


def touches_diagnosis(sentence: str, profile: dict, view=None) -> bool:
    """Lenient test, for sentences the model tagged: any distinctive word or abbreviation of the diagnosis."""
    words, upper = view or _view(sentence, profile)
    if profile["aliases"] & upper:
        return True
    return any(_has(w, words) for c in profile["components"] for w in c["words"]
               if w not in BROAD_HEADS or len(c["words"]) == 1)


def check_diagnosis_sentences(sentences: dict[int, str], tagged: list[int], final_diagnosis, primary_site) -> dict:
    """sentences: {sent_id: text}. Returns kept tags, removed tags, extra mentions and the mask to apply."""
    if not final_diagnosis or not sentences:
        return {"kept": [], "removed": list(tagged), "mentions": [], "mask": [], "aliases": []}
    prof = diagnosis_profile(final_diagnosis, primary_site, " ".join(sentences.values()))
    views = {k: _view(t, prof) for k, t in sentences.items()}
    kept = [s for s in tagged if s in sentences and touches_diagnosis(sentences[s], prof, views[s])]
    removed = [s for s in tagged if s not in kept]
    mentions = [s for s, t in sentences.items() if names_diagnosis(t, prof, views[s])]
    return {"kept": kept, "removed": removed, "mentions": mentions, "mask": sorted(set(kept) | set(mentions)),
            "aliases": sorted(prof["aliases"])}


# ---------------------------------------------------------------------------
# Veterinary cases
# ---------------------------------------------------------------------------
_SPECIES = (r"(?:dogs?|bitch|cats?|kittens?|pupp(?:y|ies)|horses?|mares?|geldings?|stallions?|foals?|pon(?:y|ies)|"
            r"cows?|heifers?|calf|calves|bulls?|steers?|ewes?|rams?|lambs?|sheep|goats?|pigs?|sows?|boars?|piglets?|"
            r"ferrets?|rabbits?|parrots?|cockatiels?|budgerigars?|macaws?|hamsters?|guinea pigs?|rats?|mice|"
            r"monkeys?|macaques?|tigers?|lions?|bears?|deer|camels?|alpacas?|llamas?|dolphins?|snakes?|pythons?|"
            r"lizards?|tortoises?|turtles?|chickens?|hens?|birds?|retrievers?|terriers?|shepherds?|bulldogs?|"
            r"poodles?|spaniels?|beagles?|dachshunds?|chihuahuas?|schnauzers?|labradors?|rottweilers?|huskies|husky|"
            r"collies?|pugs?|greyhounds?|domestic short-?hair(?:ed)?|domestic long-?hair(?:ed)?|thoroughbreds?|"
            r"holsteins?|friesians?|donkeys?|mules?|jennies|jenny|burros?|yaks?|buffalo(?:es)?|minks?|chinchillas?|"
            r"gerbils?|hedgehogs?|zebrafish|primates?|marmosets?|baboons?|piglets?|cattle|swine|poultry|broilers?)")
_NUM = r"(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several)"
_ANIMAL_INTRO = re.compile(
    rf"\b{_NUM}[\s-]*(?:year|month|week|day)s?[\s-]*old\b[^.]{{0,80}}?\b{_SPECIES}\b"
    rf"|\b(?:spayed|neutered|castrated|intact|entire)\b[^.]{{0,60}}?\b{_SPECIES}\b"
    rf"|\b{_SPECIES}\b[^.]{{0,40}}?\bwas (?:presented|referred|brought)\b", re.I)
_HUMAN_INTRO = re.compile(
    r"\b\d+(?:\.\d+)?[\s-]*(?:year|month|week|day)s?[\s-]*old\s+(?:[\w-]+\s+){0,3}?(?:man|woman|men|women|boy|girl|"
    r"patient|child|infant|gentleman|lady|neonate|newborn|baby|toddler|adolescent|teenager|primigravida|"
    r"multigravida|gravida|primipara|multipara|nulligravida|nullipara|individual|person|athlete|soldier|smoker|"
    r"farmer|worker|veterinarian|nurse|physician|student)\b|\b(?:Mr|Mrs|Ms)\.?\s+[A-Z]", re.I)
_VET_TERMS = re.compile(r"\b(spayed|neutered|breeds?|veterinar(?:y|ian)|feline|equine|bovine|porcine|ovine|caprine|"
                        r"owners?|intact (?:male|female)|domestic short-?hair)\b", re.I)


def veterinary(text: str, intro: str | None = None) -> bool:
    """An animal patient. Decided from the patient's introduction (first sentences, `intro`): a human
    introduction ("a 45-year-old woman") means human whatever animals appear later (a kitten as the source
    of tinea, a dog bite); an animal one ("a 6-year-old spayed female Labrador") means animal. Otherwise two
    or more distinct veterinary words anywhere (spayed, breed, owner, feline ...)."""
    intro = str(intro if intro is not None else text or "")[:1500]
    if _HUMAN_INTRO.search(intro):
        return False
    if _ANIMAL_INTRO.search(intro):
        return True
    found = {m.group(1).lower()[:5] for m in _VET_TERMS.finditer(str(text or ""))}
    return len(found) >= 2
