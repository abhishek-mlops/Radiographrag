"""MeSH vocabulary: read the XML release and link diagnosis and site strings to MeSH concepts.

Files (NLM, free; ASCII was discontinued in 2026):
    desc2026.gz  descriptors: UI, name, tree numbers, all entry terms
    supp2026.gz  supplementary concept records; class 3 (rare diseases) are used, each mapped to
                 one or more descriptors ("heading mapped to"), which gives them a place in the tree
Diseases are descriptors under C (and F03, mental disorders) plus class-3 supplementary records;
anatomy is A01-A10 and A13-A17 (not cells or body fluids).

Linking a string (MeshLinker.link) tries, in order:
    exact     the normalised string is a MeSH term (inverted forms included: "Carcinoma, Squamous Cell")
    unordered the same words in another order
    fuzzy     character-trigram TF-IDF cosine >= threshold, and the head word matches
    general   the same, after dropping leading modifiers ("muscle-invasive epithelioid angiosarcoma" ->
              "epithelioid angiosarcoma" -> "angiosarcoma"): a more general concept
and returns None when nothing passes. Every link keeps its method and score, so later steps can choose
how strict to be.
"""
from __future__ import annotations

import gzip
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .diagnosis import _CORE_SPLIT, _META, GENERIC, _one_edit, fold, norm_token, same_word

DISEASE_BRANCHES = ("C", "F03")
ANATOMY_BRANCHES = tuple(f"A{n:02d}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17))
_DROP = {"the", "a", "an", "of", "nos"}


def _open(path: Path):
    path = Path(path)
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def norm_term(text) -> str:
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", fold(text))
    words = [norm_token(w) for w in re.findall(r"[a-z0-9]+", t) if w not in _DROP]
    return " ".join(words)


def term_variants(term: str) -> set[str]:
    """The term and, for inverted MeSH forms, the natural order ("Leukemia, Myeloid, Acute" ->
    "Acute Myeloid Leukemia")."""
    out = {norm_term(term)}
    if "," in term:
        out.add(norm_term(" ".join(p.strip() for p in reversed(term.split(",")))))
    return {v for v in out if v}


# ---------------------------------------------------------------------------
# Reading the XML release
# ---------------------------------------------------------------------------
def read_descriptors(path: Path) -> pd.DataFrame:
    """One row per descriptor: ui, name, trees (list), terms (list of all entry terms)."""
    rows = []
    for _, el in ET.iterparse(_open(path), events=("end",)):
        if el.tag != "DescriptorRecord":
            continue
        ui = el.findtext("DescriptorUI")
        name = el.findtext("DescriptorName/String")
        trees = [t.text for t in el.findall("TreeNumberList/TreeNumber") if t.text]
        terms = sorted({t.text for t in el.findall("ConceptList/Concept/TermList/Term/String") if t.text} | {name})
        rows.append({"ui": ui, "name": name, "trees": trees, "terms": terms})
        el.clear()
    return pd.DataFrame(rows, columns=["ui", "name", "trees", "terms"])


def read_supplementary(path: Path, classes=("3",)) -> pd.DataFrame:
    """Supplementary records of the given SCR classes (3 = rare disease): ui, name, mapped_to (descriptor
    UIs), terms."""
    rows = []
    for _, el in ET.iterparse(_open(path), events=("end",)):
        if el.tag != "SupplementalRecord":
            continue
        if el.get("SCRClass") in classes:
            mapped = [u.text.lstrip("*") for u in el.findall("HeadingMappedToList/HeadingMappedTo/"
                                                             "DescriptorReferredTo/DescriptorUI") if u.text]
            name = el.findtext("SupplementalRecordName/String")
            terms = sorted({t.text for t in el.findall("ConceptList/Concept/TermList/Term/String") if t.text}
                           | {name})
            rows.append({"ui": el.findtext("SupplementalRecordUI"), "name": name, "mapped_to": mapped,
                         "terms": terms})
        el.clear()
    return pd.DataFrame(rows, columns=["ui", "name", "mapped_to", "terms"])


class MeshVocab:
    """Descriptors and supplementary records, with the tree for IS_A edges."""

    def __init__(self, descriptors: pd.DataFrame, supplementary: pd.DataFrame | None = None):
        self.desc = descriptors.reset_index(drop=True)
        self.supp = (supplementary if supplementary is not None else
                     pd.DataFrame(columns=["ui", "name", "mapped_to", "terms"])).reset_index(drop=True)
        self.name = dict(zip(self.desc["ui"], self.desc["name"])) | dict(zip(self.supp["ui"], self.supp["name"]))
        self.trees = dict(zip(self.desc["ui"], self.desc["trees"]))
        self.tree_ui = {t: u for u, ts in self.trees.items() for t in ts}
        self.mapped = dict(zip(self.supp["ui"], self.supp["mapped_to"]))

    @classmethod
    def from_files(cls, desc_path: Path, supp_path: Path | None = None, cache_dir: Path | None = None):
        """Read the XML (slow for supplementary records: a few minutes), with a parquet cache."""
        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            cd, cs = cache_dir / f"mesh_desc_{Path(desc_path).name}.parquet", None
            if supp_path:
                cs = cache_dir / f"mesh_supp_{Path(supp_path).name}.parquet"
            if cd.exists() and (cs is None or cs.exists()):
                return cls(pd.read_parquet(cd), pd.read_parquet(cs) if cs else None)
        desc = read_descriptors(desc_path)
        supp = read_supplementary(supp_path) if supp_path else None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            desc.to_parquet(cd, index=False)
            if supp is not None:
                supp.to_parquet(cs, index=False)
        return cls(desc, supp)

    def in_branches(self, ui: str, branches) -> bool:
        if ui in self.mapped:
            return any(self.in_branches(m, branches) for m in self.mapped[ui])
        return any(t.startswith(branches) for t in self.trees.get(ui, []))

    def entries(self, branches, with_supplementary: bool) -> pd.DataFrame:
        """(ui, term, preferred) for every term of concepts in the branches."""
        rows = []
        keep = self.desc[self.desc["trees"].map(lambda ts: any(t.startswith(branches) for t in ts))]
        for ui, name, terms in zip(keep["ui"], keep["name"], keep["terms"]):
            rows += [(ui, t, t == name) for t in terms]
        if with_supplementary and len(self.supp):
            for ui, name, terms in zip(self.supp["ui"], self.supp["name"], self.supp["terms"]):
                if self.in_branches(ui, branches):
                    rows += [(ui, t, t == name) for t in terms]
        return pd.DataFrame(rows, columns=["ui", "term", "preferred"])

    def parents(self, ui: str) -> list[str]:
        """Direct parents: tree-number parents for a descriptor, mapped descriptors for a supplementary record."""
        if ui in self.mapped:
            return [m for m in self.mapped[ui] if m in self.trees]
        out = []
        for t in self.trees.get(ui, []):
            if "." in t:
                p = self.tree_ui.get(t.rsplit(".", 1)[0])
                if p and p not in out:
                    out.append(p)
        return out

    def depth(self, ui: str) -> int:
        """Shallowest tree level (C04 Neoplasms = 1, C04.557 = 2 ...); a supplementary record sits one below its
        mapped heading."""
        if ui in self.mapped:
            return 1 + min((self.depth(m) for m in self.mapped[ui] if m in self.trees), default=0)
        return min((t.count(".") + 1 for t in self.trees.get(ui, [])), default=0)

    def depths(self) -> dict:
        return {u: self.depth(u) for u in list(self.trees) + list(self.mapped)}

    def is_a_closure(self, uis) -> list[tuple[str, str]]:
        """(child, parent) edges from the given concepts up to the tree roots."""
        edges, seen, todo = [], set(), [u for u in uis if u]
        while todo:
            u = todo.pop()
            if u in seen:
                continue
            seen.add(u)
            for p in self.parents(u):
                edges.append((u, p))
                todo.append(p)
        return sorted(set(edges))


# ---------------------------------------------------------------------------
# Linking strings to concepts
# ---------------------------------------------------------------------------
SITE_ADJECTIVES = {
    "pulmonary": "lung", "renal": "kidney", "hepatic": "liver", "gastric": "stomach", "cutaneous": "skin",
    "dermal": "skin", "colonic": "colon", "cerebral": "brain", "ovarian": "ovary", "testicular": "testis",
    "uterine": "uterus", "mammary": "breast", "pancreatic": "pancreas", "splenic": "spleen", "oral": "mouth",
    "nasal": "nose", "orbital": "orbit", "osseous": "bone", "intestinal": "intestine", "duodenal": "duodenum",
    "rectal": "rectum", "esophageal": "esophagus", "oesophageal": "esophagus", "laryngeal": "larynx",
    "pharyngeal": "pharynx", "lingual": "tongue", "gingival": "gingiva", "adrenal": "adrenal gland",
    "prostatic": "prostate", "cardiac": "heart", "myocardial": "myocardium", "pleural": "pleura",
    "peritoneal": "peritoneum", "mediastinal": "mediastinum", "cerebellar": "cerebellum",
    "thyroidal": "thyroid gland", "parotid": "parotid gland", "vulvar": "vulva", "vaginal": "vagina",
    "penile": "penis", "scrotal": "scrotum", "biliary": "biliary tract", "ocular": "eye", "retinal": "retina",
    "conjunctival": "conjunctiva", "palatal": "palate", "maxillary": "maxilla", "mandibular": "mandible",
    "nodal": "lymph node", "tonsillar": "palatine tonsil", "vesical": "urinary bladder", "bladder": "urinary bladder",
    "thyroid": "thyroid gland", "breasts": "breast",
}
# Phrase -> MeSH wording, applied before position words are dropped; underscores keep a replacement whole
# ("lateral_ventricles" must not lose "lateral").
SITE_PHRASES = sorted({
    "upper lobe": "lung", "lower lobe": "lung", "middle lobe": "lung", "lingula": "lung",
    "left atrium": "heart_atria", "right atrium": "heart_atria", "atrium": "heart_atria", "atria": "heart_atria",
    "left ventricle": "heart_ventricle", "right ventricle": "heart_ventricle", "small bowel": "small_intestine",
    "large bowel": "large_intestine", "bowel": "intestine", "retroperitoneum": "retroperitoneal_space",
    "retroperitoneal": "retroperitoneal_space", "pituitary": "pituitary_gland", "pineal": "pineal_gland",
    "suprasellar": "sella_turcica", "sellar": "sella_turcica", "sella": "sella_turcica",
    "lateral ventricle": "lateral_ventricle", "third ventricle": "third_ventricle", "fourth ventricle": "fourth_ventricle",
    "posterior fossa": "cranial_fossa_posterior", "anterior fossa": "cranial_fossa_anterior",
    "middle fossa": "cranial_fossa_middle", "leptomeninge": "meninge", "leptomeningeal": "meninge",
    "intracranial": "brain", "inguinal": "groin", "gluteal": "buttock", "submandibular": "submandibular_gland",
    "sublingual": "sublingual_gland", "parieto occipital": "parietal_lobe", "fronto parietal": "frontal_lobe",
    "temporal region": "temporal_lobe", "frontal region": "frontal_lobe", "parietal region": "parietal_lobe",
    "occipital region": "occipital_lobe",
}.items(), key=lambda kv: -len(kv[0]))
SINGLE_SITES = {"frontal": "frontal lobe", "temporal": "temporal lobe", "parietal": "parietal lobe",
                "occipital": "occipital lobe", "cerebellar": "cerebellum", "flank": "abdomen"}
POSITION_WORDS = {"left", "right", "bilateral", "upper", "lower", "inner", "outer", "anterior", "posterior", "distal",
                  "proximal", "medial", "lateral", "superior", "inferior", "apical", "region", "area", "side",
                  "multiple", "both", "entire", "whole", "deep", "superficial"}


class MeshLinker:
    def __init__(self, entries: pd.DataFrame, names: dict, threshold: float = 0.85, kind: str = "diagnosis",
                 depths: dict | None = None, min_general_depth: int = 2):
        """depths: tree level per concept; a `general` link (modifiers dropped) never lands on a top-level
        category such as Neoplasms (C04) or Infections (C01), which would lump unrelated cases together."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.names, self.threshold, self.kind = names, threshold, kind
        self.depths, self.min_general_depth = depths or {}, min_general_depth
        exact, bag, terms, owners = {}, {}, [], []
        for ui, term, pref in entries.sort_values("preferred", ascending=False).itertuples(index=False):
            for v in term_variants(term):
                exact.setdefault(v, ui)            # preferred names first, so they win collisions
                bag.setdefault(" ".join(sorted(set(v.split()))), ui)
                terms.append(v)
                owners.append(ui)
        self.exact, self.bag = exact, bag
        self.terms, self.owners = terms, np.array(owners)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), sublinear_tf=True, dtype=np.float32)
        self.matrix = self.vec.fit_transform(terms).tocsr() if terms else None
        self._analyze = self.vec.build_analyzer()
        self._cache: dict[str, dict | None] = {}
        self._fuzzy_cache: dict[str, tuple | None] = {}
        self._head_cache: dict[str, np.ndarray] = {}
        word_terms: dict[str, list[int]] = {}
        for i, t in enumerate(terms):
            for w in set(t.split()):
                word_terms.setdefault(w, []).append(i)
        self.word_terms = {w: np.array(ix) for w, ix in word_terms.items()}
        self.words_by_prefix: dict[str, list[str]] = {}
        for w in self.word_terms:
            self.words_by_prefix.setdefault(w[:3], []).append(w)

    def _head_rows(self, head: str) -> np.ndarray:
        """Rows of terms containing the head word or a derived form of it (the only terms a fuzzy match
        may land on, so only these are compared)."""
        if head not in self._head_cache:
            ws = [w for w in self.words_by_prefix.get(head[:3], []) if same_word(head, w)]
            rows = np.unique(np.concatenate([self.word_terms[w] for w in ws])) if ws else np.zeros(0, int)
            self._head_cache[head] = rows
        return self._head_cache[head]

    def _lookup(self, q: str):
        if not q:
            return None
        if q in self.exact:
            return str(self.exact[q]), 1.0, "exact"
        b = " ".join(sorted(set(q.split())))
        if b in self.bag:
            return str(self.bag[b]), 0.99, "unordered"
        return None

    def _fuzzy(self, q: str):
        """Best trigram TF-IDF match among terms sharing the head word ("papillary thyroid carcinoma" must
        stay a carcinoma)."""
        if self.matrix is None or len(q) < 4:
            return None
        if q in self._fuzzy_cache:
            return self._fuzzy_cache[q]
        out = None
        rows = self._head_rows(q.split()[-1])
        if len(rows):
            sims = (self.vec.transform([q]) @ self.matrix[rows].T).toarray()[0]
            grams = self._analyze(q)                       # trigrams MeSH never uses are ignored by TF-IDF:
            known = sum(g in self.vec.vocabulary_ for g in grams) / max(len(grams), 1)   # count them against
            qwords = q.split()
            for j in np.argsort(-sims)[:8]:
                score = float(sims[j]) * known ** 0.5
                if score < self.threshold:
                    break
                if self._adds_words(self.terms[rows[j]], qwords):   # "phyllodes tumor of the prostate"
                    continue
                out = (str(self.owners[rows[j]]), score, "fuzzy")
                break
        self._fuzzy_cache[q] = out
        return out

    @staticmethod
    def _adds_words(term: str, qwords) -> bool:
        """The term has a distinctive word the query lacks (prostate, familial, calcifying for
        "noncalcifying"): a different concept, not a spelling variant."""
        def close(w, x):
            if same_word(w, x) or (len(w) >= 6 and w[:2] == x[:2] and _one_edit(w, x)):
                return True
            short, long_ = sorted((w, x), key=len)          # "squamo" (a typo, plural-stripped) ~ "squamous"
            return len(short) >= 6 and long_.startswith(short) and len(long_) - len(short) <= 3
        qset = set(qwords)
        if any(any(c.isdigit() for c in w) and w not in qset for w in term.split()):
            return True                                       # "chromosome 9" is not "chromosome 16"
        return any(len(w) >= 4 and w not in GENERIC and not any(close(w, x) for x in qwords) for w in term.split())

    def _candidates(self, text: str) -> list[str]:
        """The string, without brackets and meta words, its core (before 'of', 'with' ...), and for sites the
        part after 'of' ("lobe of the lung" -> lung)."""
        s = _META.sub("", str(text))
        bare = re.sub(r"\([^)]*\)", " ", s)
        core = _CORE_SPLIT.split(bare, maxsplit=1)[0]
        out = [s, bare, core]
        if self.kind == "organ":
            parts = re.split(r"\bof\b", bare, flags=re.I)
            out += [parts[-1]] if len(parts) > 1 else []
        return list(dict.fromkeys(x.strip() for x in out if x.strip()))

    def _base(self, text: str) -> str:
        """What the head-dropping fallback works on: the core of a diagnosis, the last 'of' part of a site."""
        bare = re.sub(r"\([^)]*\)", " ", _META.sub("", str(text)))
        if self.kind == "organ":
            return re.split(r"\bof\b", bare, flags=re.I)[-1]
        return _CORE_SPLIT.split(bare, maxsplit=1)[0]

    def _prepare(self, text: str) -> str:
        q = norm_term(text)
        if self.kind == "organ":
            for phrase, repl in SITE_PHRASES:              # before position words go: "upper lobe" is lung
                spaced = repl.replace("_", " ")
                if re.search(rf"\b{spaced}\b", q):          # already the full name: protect it ("lateral ventricle")
                    q = re.sub(rf"\b{spaced}\b", repl, q)
                else:
                    q = re.sub(rf"\b{phrase}\b", repl, q)
            words = [SITE_ADJECTIVES.get(w, w) for w in q.split() if w not in POSITION_WORDS]
            if len(words) == 1 and words[0] in SINGLE_SITES:
                words = [SINGLE_SITES[words[0]]]
            q = norm_term(" ".join(w.replace("_", " ") for w in words))
        return q

    def _catch_all(self, ui) -> bool:
        """A concept named only by generic words ("Disease", "Syndrome", "Neoplasms"): never a `general` target,
        or "Paget's disease" would become just Disease."""
        from .diagnosis import GENERIC, STOP, tokens
        toks = [t for t in tokens(self.names.get(ui, "")) if t not in STOP]
        return bool(toks) and all(t in GENERIC or t in {"neoplasm", "neoplasms", "disease", "diseases"} for t in toks)

    def link(self, text) -> dict | None:
        if text is None or not str(text).strip():
            return None
        key = str(text)
        if key in self._cache:
            return self._cache[key]
        found = None
        for cand in self._candidates(key):
            q = self._prepare(cand)
            found = self._lookup(q) or self._fuzzy(q)
            if found:
                break
        if not found:                                         # drop leading modifiers: a more general concept
            words = self._prepare(self._base(key)).split()
            shorter = [words[i:] for i in range(1, len(words))]   # "malignant glomus tumor" -> "glomus tumor"
            if self.kind == "organ":                          # "lung nodule": the organ comes first
                shorter = [words[:j] for j in range(len(words) - 1, 0, -1)] + shorter
            for ws in shorter:
                q = " ".join(ws)
                hit = self._lookup(q) or self._fuzzy(q)
                if hit and (self.depths.get(hit[0], 99) < self.min_general_depth or self._catch_all(hit[0])):
                    continue                                  # "phosphaturic mesenchymal tumor" is not just Neoplasms
                if hit:
                    found = (hit[0], hit[1] * 0.9, "general")
                    break
        out = None
        if found:
            out = {"ui": found[0], "name": self.names.get(found[0], found[0]), "score": round(float(found[1]), 3),
                   "method": found[2]}
        self._cache[key] = out
        return out


def make_linkers(vocab: MeshVocab, threshold: float = 0.85) -> tuple[MeshLinker, MeshLinker]:
    """(diagnosis linker, site linker) as steps 7 and 9 use them."""
    depths = vocab.depths()
    dx = MeshLinker(vocab.entries(DISEASE_BRANCHES, with_supplementary=True), vocab.name, threshold=threshold,
                    kind="diagnosis", depths=depths)
    organ = MeshLinker(vocab.entries(ANATOMY_BRANCHES, with_supplementary=False), vocab.name, threshold=threshold,
                       kind="organ", depths=depths)
    return dx, organ


_RANK = {"exact": 4, "unordered": 3, "fuzzy": 2, "general": 1}


def best_link(linker, texts) -> dict | None:
    """The best link over several spellings of one diagnosis (as written, abbreviations expanded)."""
    if linker is None:
        return None
    hits = [h for h in (linker.link(t) for t in dict.fromkeys(t for t in texts if t)) if h]
    return max(hits, key=lambda h: (_RANK[h["method"]], h["score"])) if hits else None


def link_diagnosis(linker, dx: str, local: dict | None = None) -> list[tuple[str, dict | None]]:
    """[(text, link)] for a final diagnosis: the whole if it links well, else its parts ("Alport syndrome and
    Wilson's disease"), never a qualifier on its own ("NOS", "WHO grade I"). Abbreviations are expanded with
    the case's own definitions (`local`) and the common list."""
    from .diagnosis import _split_parts, content_tokens, expand_abbreviations
    whole = best_link(linker, [dx, expand_abbreviations(dx, local)])
    if whole and whole["method"] != "general":
        return [(dx, whole)]
    parts = [p.strip() for p in _split_parts(dx) if content_tokens(p)]
    expanded = expand_abbreviations(dx, local)
    if len(parts) <= 1 and expanded != dx:    # "GIST and HCC" splits once spelled out
        spelled = [p.strip() for p in _split_parts(expanded) if content_tokens(p)]
        parts = spelled if len(spelled) > 1 else parts
    if len(parts) <= 1:                       # one real part once qualifiers go: "SFT, WHO grade I"
        one = best_link(linker, [parts[0], expand_abbreviations(parts[0], local)]) if parts and parts[0] != dx else None
        hits = [h for h in (whole, one) if h]
        return [(dx, max(hits, key=lambda h: (_RANK[h["method"]], h["score"])) if hits else None)]
    return [(p, best_link(linker, [p, expand_abbreviations(p, local)])) for p in parts]
