"""Step 10: retrieve similar past cases (graph split) for a masked benchmark question.

Four retrievers rank the knowledge-base cases (graph split, a stated final diagnosis, human patients):

    graph   the question's marker results, microscopic findings and site, extracted from the masked
            question with the step 5 prompts, matched against the Marker, Finding and Organ nodes:
            an agreeing marker result adds its weight, an opposite one subtracts it (weights are
            inverse document frequencies over the knowledge base)
    image   pathology images (CONCH), compared only with images of the same kind and stain; a case
            scores its best image pair
    bm25    BM25 over each case's text and captions
    dense   MedCPT article-encoder chunks: for each question chunk the best chunk of a case, averaged

Fusion is reciprocal-rank fusion (RRF). Cases whose marker results contradict the question more than
they agree are demoted, and at most `cap` cases per diagnosis stay in the top of the list so that the
evidence covers several candidate diagnoses.

Evaluation needs no LLM: a retrieved case is a hit when its final diagnosis is the gold one (same
specific MeSH concept, or its words contain all the gold's content words), and "related" when it is
one or two IS_A steps away, a sibling under a specific parent, or names the gold loosely.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from .diagnosis import (
    _DISEASY, BROAD_HEADS, STAGE_WORDS, STOP, _all_abbreviations, _split_parts, content_tokens, diagnosis_profile,
    expand_abbreviations, names_diagnosis, tokens,
)
from .text_prep import make_chunks

PLACEHOLDER = re.compile(r"\[(?:diagnosis|caption) withheld\]")
CAPTION_HIDDEN = "[caption withheld]"
UNSPECIFIC_STAINS = {"unknown", "multiple", "none", "", None}
IMAGE_KINDS = {"micrograph", "gross"}
OPPOSITE = {"positive": "negative", "negative": "positive"}
SPECIFIC_LINKS = {"exact", "unordered", "fuzzy"}
RETRIEVERS = ("graph", "image", "bm25", "dense")


def clean_text(text) -> str:
    """Question text for the lexical and dense retrievers: the placeholders carry no evidence."""
    return re.sub(r"\s+", " ", PLACEHOLDER.sub(" ", str(text or ""))).strip()


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
def query_sentences(records) -> pd.DataFrame:
    """Visible sentences as the step 5 case prompt numbers them (hidden sentences leave gaps)."""
    rows = [{"case_id": r["case_id"], "sent_id": int(s["sent_id"]), "text": s["text"]}
            for r in records for s in r["query"]["sentences"]]
    return pd.DataFrame(rows, columns=["case_id", "sent_id", "text"])


def query_images(records, model: str | None = None) -> pd.DataFrame:
    """One row per question image; a withheld caption becomes empty (nothing to extract)."""
    rows = []
    for r in records:
        for im in r["query"]["images"]:
            cap = str(im.get("caption") or "")
            rows.append({"file": im["file"], "case_id": r["case_id"], "caption": "" if cap.strip() == CAPTION_HIDDEN
                         else cap, "stain_primary": im.get("stain_primary"), "image_kind": im.get("image_kind"),
                         "emb_row": int(im.get(f"emb_row_{model}", -1)) if model else -1})
    return pd.DataFrame(rows, columns=["file", "case_id", "caption", "stain_primary", "image_kind", "emb_row"])


def query_chunks(records) -> pd.DataFrame:
    """The visible sentences grouped as step 4 groups case text, placeholders removed."""
    rows = []
    for r in records:
        sents = [t for t in (clean_text(s["text"]) for s in r["query"]["sentences"]) if t]
        for n, (a, b) in enumerate(make_chunks(sents), 1):
            rows.append({"chunk_id": f"{r['case_id']}#q{n}", "case_id": r["case_id"], "text": " ".join(sents[a:b + 1])})
    return pd.DataFrame(rows, columns=["chunk_id", "case_id", "text"])


def query_document(record) -> str:
    """Everything visible: sentences and captions."""
    caps = [im.get("caption") for im in record["query"]["images"]]
    return clean_text(" ".join([record["query"]["text"], *[c for c in dict.fromkeys(caps) if c]]))


# ---------------------------------------------------------------------------
# Ranking helpers
# ---------------------------------------------------------------------------
def top_k(scores: np.ndarray, k: int, floor: float = -np.inf) -> tuple[np.ndarray, np.ndarray]:
    """Indexes and scores of the k best entries above floor, best first (ties: lower index first)."""
    ok = np.flatnonzero(scores > floor)
    if not len(ok):
        return ok, scores[ok]
    if len(ok) > k:
        part = np.argpartition(-scores[ok], k - 1)[:k]
        ok = ok[part]
    order = np.lexsort((ok, -scores[ok]))
    return ok[order], scores[ok[order]]


def segment_max(sims: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Max over consecutive column segments (rows sorted by case): (n_query, n_items) -> (n_query, n_segments)."""
    if sims.shape[1] == 0:
        return np.zeros((sims.shape[0], 0), sims.dtype)
    return np.maximum.reduceat(sims, starts, axis=1)


def rrf(rankings: dict, k: int = 60, weights: dict | None = None) -> dict:
    """Reciprocal-rank fusion: {name: [item, ...] best first} -> {item: score}."""
    out: dict = defaultdict(float)
    for name, items in rankings.items():
        w = (weights or {}).get(name, 1.0)
        for rank, item in enumerate(items, 1):
            out[item] += w / (k + rank)
    return dict(out)


def fuse(rankings: dict, k: int = 60, weights: dict | None = None, agree: dict | None = None,
         contra: dict | None = None, demote: float | None = 0.5) -> tuple[list, dict]:
    """RRF, then cases whose marker results contradict the question more often than they agree are
    multiplied by `demote` (None: no demotion). Returns (items best first, scores)."""
    scores = rrf(rankings, k, weights)
    if demote is not None and contra:
        for c in scores:
            if contra.get(c, 0) > (agree or {}).get(c, 0):
                scores[c] *= demote
    return sorted(scores, key=lambda c: (-scores[c], str(c))), scores


def diversity_cap(items: list, key_of: dict, cap: int = 2, depth: int = 10) -> list:
    """At most `cap` items per key within the first `depth` places; the rest move down, order kept."""
    if not cap:
        return list(items)
    head, rest, seen = [], [], defaultdict(int)
    for it in items:
        k = key_of.get(it, it)
        if len(head) < depth and seen[k] < cap:
            head.append(it)
            seen[k] += 1
        else:
            rest.append(it)
    return head + rest


# ---------------------------------------------------------------------------
# Knowledge base (graph split)
# ---------------------------------------------------------------------------
class KnowledgeBase:
    """The graph cases that can serve as evidence: a final diagnosis, not veterinary."""

    def __init__(self, graph: dict, include_undiagnosed: bool = False):
        N, E = graph["nodes"], graph["edges"]
        case = N["Case"]
        keep = ~case["veterinary"].fillna(False).astype(bool)
        if not include_undiagnosed:
            keep &= case["final_diagnosis"].notna() & case["final_diagnosis"].astype(str).str.strip().ne("")
        self.cases = case[keep].reset_index(drop=True)
        self.ids = self.cases["case_id"].tolist()
        self.index = {c: i for i, c in enumerate(self.ids)}
        self.n = len(self.ids)
        dw = E.get("DIAGNOSED_WITH", pd.DataFrame(columns=["src", "dst", "role", "link_method"]))
        fin = dw[(dw["role"] == "final") & dw["src"].isin(self.index)]
        spec = fin[fin["link_method"].isin(SPECIFIC_LINKS)]
        self.dx_specific = spec.groupby("src")["dst"].agg(list).to_dict()
        self.dx_nodes = fin[~fin["dst"].astype(str).str.startswith("TXT:")].groupby("src")["dst"].agg(list).to_dict()
        links = fin[~fin["dst"].astype(str).str.startswith("TXT:")]
        part = links["part"] if "part" in links else pd.Series(0, index=links.index)
        self.dx_links = {c: list(zip(g["dst"], g["link_method"], pd.to_numeric(part[g.index], errors="coerce")))
                         for c, g in links.groupby("src")}       # (concept, link method, part; part 0 = the main one)
        # one diagnosis per case, for the cap: its first specific MeSH concept, else its words (a `general`
        # link such as "Neoplasms, Connective Tissue" would lump different diagnoses together)
        first = spec.sort_values(["src", "part"], na_position="last").drop_duplicates("src")
        self.dx_key = dict(zip(first["src"], first["dst"]))
        dx_names = dict(zip(N["Diagnosis"]["diagnosis"], N["Diagnosis"]["name"])) if "Diagnosis" in N else {}
        self.node_name = dx_names
        self.dx_name = {c: dx_names.get(d, d) for c, d in self.dx_key.items()}
        self.text = dict(zip(self.cases["case_id"], self.cases["final_diagnosis"].fillna("").astype(str)))
        for c in self.ids:
            self.dx_key.setdefault(c, "TXT:" + " ".join(tokens(self.text[c])))
        li = E.get("LOCATED_IN", pd.DataFrame(columns=["src", "dst"]))
        self.organ = dict(zip(li["src"], li["dst"]))
        self.images = N.get("Image", pd.DataFrame(columns=["file", "case_id"]))
        self.images = self.images[self.images["case_id"].isin(self.index)].reset_index(drop=True)
        self.chunks = N.get("Chunk", pd.DataFrame(columns=["chunk_id", "case_id", "text", "emb_row"]))
        self.chunks = self.chunks[self.chunks["case_id"].isin(self.index)].reset_index(drop=True)
        # markers and findings
        cm = graph.get("case_markers")
        if cm is None:
            cm = pd.DataFrame(columns=["case_id", "marker", "result"])
        self.markers = cm[cm["case_id"].isin(self.index)][["case_id", "marker", "result"]].reset_index(drop=True)
        hf = E.get("HAS_FINDING", pd.DataFrame(columns=["src", "dst"]))
        sh = E.get("SHOWS", pd.DataFrame(columns=["src", "dst"]))
        img_case = dict(zip(N.get("Image", pd.DataFrame(columns=["file", "case_id"]))["file"],
                            N.get("Image", pd.DataFrame(columns=["file", "case_id"]))["case_id"]))
        f = pd.concat([pd.DataFrame({"case_id": hf["src"], "finding": hf["dst"]}),
                       pd.DataFrame({"case_id": sh["src"].map(img_case), "finding": sh["dst"]})], ignore_index=True)
        self.findings = f[f["case_id"].isin(self.index)].drop_duplicates().reset_index(drop=True)

    def documents(self) -> list[str]:
        """Text per case for BM25: chunks in order, then the image captions."""
        text = self.chunks.sort_values(["case_id", "order"] if "order" in self.chunks else ["case_id"]) \
            .groupby("case_id")["text"].apply(" ".join).to_dict()
        caps = self.images.groupby("case_id")["caption"].apply(
            lambda s: " ".join(dict.fromkeys(c for c in s.fillna("") if c))).to_dict() if "caption" in self.images else {}
        return [f"{text.get(c, '')} {caps.get(c, '')}".strip() for c in self.ids]


# ---------------------------------------------------------------------------
# Retrievers
# ---------------------------------------------------------------------------
def _idf(n_docs: int, df: int) -> float:
    return math.log(1.0 + n_docs / (1.0 + df))


class GraphRetriever:
    def __init__(self, kb: KnowledgeBase, organ_parents=None, contra_weight: float = 1.0):
        self.n, self.contra_weight = kb.n, contra_weight
        m = kb.markers[kb.markers["result"].isin(OPPOSITE)]
        idx = m["case_id"].map(kb.index).to_numpy()
        self.post = {k: np.unique(idx[g]) for k, g in m.groupby(["marker", "result"]).indices.items()}
        self.n_results = np.bincount(idx.astype(int), minlength=self.n) if len(idx) else np.zeros(self.n, int)
        fi = kb.findings["case_id"].map(kb.index).to_numpy()
        self.find = {k: np.unique(fi[g]) for k, g in kb.findings.groupby("finding").indices.items()}
        organ = defaultdict(list)
        for c, u in kb.organ.items():
            if c in kb.index:
                organ[u].append(kb.index[c])
        self.organ = {u: np.array(v) for u, v in organ.items()}
        self.organ_parents = organ_parents or (lambda u: [])
        self.children = defaultdict(set)
        for u in self.organ:
            for p in self.organ_parents(u):
                self.children[p].add(u)

    def weight(self, post: dict, key) -> float:
        hit = post.get(key)
        return _idf(self.n, 0 if hit is None else len(hit))

    def score(self, markers: dict, findings=(), site: str | None = None):
        """markers: {marker: result}. Returns (score, n_agree, n_contra), arrays over the knowledge base.

        Ties (common with one or two common markers) go to the case whose positive and negative results
        overlap the question's most (Jaccard, added as a thousandth), not to the order of the table."""
        s = np.zeros(self.n, np.float32)
        agree, contra = np.zeros(self.n, np.int16), np.zeros(self.n, np.int16)
        for mk, res in markers.items():
            if res not in OPPOSITE:
                continue
            same, opp = self.post.get((mk, res)), self.post.get((mk, OPPOSITE[res]))
            w = self.weight(self.post, (mk, res))
            if same is not None:
                s[same] += w
                agree[same] += 1
            if opp is not None:                             # the less surprising of the two results sets the cost
                s[opp] -= self.contra_weight * min(w, self.weight(self.post, (mk, OPPOSITE[res])))
                contra[opp] += 1
        for fk in set(findings):
            hit = self.find.get(fk)
            if hit is not None:
                s[hit] += self.weight(self.find, fk)
        if site:
            hit = self.organ.get(site)
            if hit is not None:
                s[hit] += self.weight(self.organ, site)
            near = set(self.organ_parents(site)) | self.children.get(site, set())
            for u in near:                                  # one step up or down the anatomy tree: half
                hit = self.organ.get(u)
                if hit is not None:
                    s[hit] += 0.5 * self.weight(self.organ, u)
        n_q = sum(r in OPPOSITE for r in markers.values())
        union = self.n_results + n_q - agree
        s += 1e-3 * np.divide(agree, union, out=np.zeros(self.n, np.float32), where=union > 0).astype(np.float32)
        return s, agree, contra


class ImageRetriever:
    """Cosine between question images and knowledge-base images of the same kind and stain."""

    def __init__(self, kb: KnowledgeBase, emb: np.ndarray, row_col: str = "emb_row"):
        im = kb.images
        ok = im[row_col].ge(0) if row_col in im else pd.Series(False, index=im.index)
        if "image_ok" in im:
            ok &= im["image_ok"].fillna(False).astype(bool)
        im = im[ok]
        self.n, self.emb = kb.n, emb
        self.case = im["case_id"].map(kb.index).to_numpy()
        self.row = im[row_col].to_numpy().astype(int)
        self.kind = im["image_kind"].where(im["image_kind"].isin(IMAGE_KINDS)).to_numpy() \
            if "image_kind" in im else np.full(len(im), None)
        self.stain = im["stain_primary"].where(~im["stain_primary"].isin(UNSPECIFIC_STAINS)).to_numpy() \
            if "stain_primary" in im else np.full(len(im), None)
        self._groups: dict = {}

    @staticmethod
    def key(kind, stain) -> tuple:
        return (kind if kind in IMAGE_KINDS else None, None if stain in UNSPECIFIC_STAINS or pd.isna(stain) else stain)

    def _group(self, key):
        if key not in self._groups:
            kind, stain = key
            sel = np.ones(len(self.case), bool)
            if kind is not None:
                sel &= self.kind == kind
            if stain is not None:
                sel &= self.stain == stain
            if not sel.any() and key != (None, None):
                self._groups[key] = self._group((None, None))
                return self._groups[key]
            ix = np.flatnonzero(sel)
            ix = ix[np.argsort(self.case[ix], kind="stable")]
            cases = self.case[ix]
            starts = np.flatnonzero(np.r_[True, cases[1:] != cases[:-1]]) if len(ix) else np.zeros(0, int)
            mat = self.emb[self.row[ix]].astype(np.float32)
            self._groups[key] = (mat, starts, cases[starts] if len(ix) else np.zeros(0, int))
        return self._groups[key]

    def score(self, vectors) -> np.ndarray:
        """vectors: [(vector, kind, stain)]. Best cosine per case over all pairs; -inf for cases never compared."""
        s = np.full(self.n, -np.inf, np.float32)
        for vec, kind, stain in vectors:
            mat, starts, cases = self._group(self.key(kind, stain))
            if not len(cases):
                continue
            best = segment_max((mat @ np.asarray(vec, np.float32))[None, :], starts)[0]
            s[cases] = np.maximum(s[cases], best)
        return s


class DenseRetriever:
    """MedCPT chunks: for each question chunk the best chunk of each case, then over question chunks the
    mean ("mean", the default) or the best ("max")."""

    def __init__(self, kb: KnowledgeBase, emb: np.ndarray, row_col: str = "emb_row", block: int = 8):
        ch = kb.chunks[kb.chunks[row_col].ge(0)] if row_col in kb.chunks else kb.chunks.iloc[:0]
        cases = ch["case_id"].map(kb.index).to_numpy()
        order = np.argsort(cases, kind="stable")
        cases = cases[order]
        self.n, self.block = kb.n, block
        self.mat = emb[ch[row_col].to_numpy().astype(int)[order]].astype(np.float32) if len(ch) else \
            np.zeros((0, emb.shape[1] if emb.ndim == 2 else 0), np.float32)
        self.starts = np.flatnonzero(np.r_[True, cases[1:] != cases[:-1]]) if len(cases) else np.zeros(0, int)
        self.cases = cases[self.starts] if len(cases) else np.zeros(0, int)

    def scores(self, q: np.ndarray) -> dict:
        """{"mean": ..., "max": ...} from one pass; -inf for cases without chunks."""
        mean, best = np.full(self.n, -np.inf, np.float32), np.full(self.n, -np.inf, np.float32)
        q = np.asarray(q, np.float32)
        if not len(q) or not len(self.cases):
            return {"mean": mean, "max": best}
        total = np.zeros(len(self.cases), np.float32)
        top = np.full(len(self.cases), -np.inf, np.float32)
        for i in range(0, len(q), self.block):              # bounded memory: a few question chunks at a time
            per = segment_max(q[i:i + self.block] @ self.mat.T, self.starts)
            total += per.sum(axis=0)
            top = np.maximum(top, per.max(axis=0))
        mean[self.cases], best[self.cases] = total / len(q), top
        return {"mean": mean, "max": best}

    def score(self, q: np.ndarray, how: str = "mean") -> np.ndarray:
        return self.scores(q)[how]


class BM25:
    """Okapi BM25 over whole documents; each distinct question term counts once."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75, stop=STOP):
        from scipy.sparse import csr_matrix
        self.stop = set(stop)
        vocab: dict[str, int] = {}
        rows, cols = [], []
        for i, d in enumerate(docs):
            ids = [vocab.setdefault(t, len(vocab)) for t in self.terms(d)]
            rows.append(np.full(len(ids), i, np.int32))
            cols.append(np.asarray(ids, np.int32))
        self.vocab = vocab
        r = np.concatenate(rows) if rows else np.zeros(0, np.int32)
        c = np.concatenate(cols) if cols else np.zeros(0, np.int32)
        tf = csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(docs), max(len(vocab), 1)))
        tf.sum_duplicates()
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avg = dl.mean() if len(dl) and dl.mean() > 0 else 1.0
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1.0 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = np.repeat(k1 * (1 - b + b * dl / avg), np.diff(tf.indptr)).astype(np.float32)
        w = tf.data * (k1 + 1) / (tf.data + norm) * self.idf[tf.indices]
        self.matrix = csr_matrix((w.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape).tocsc()
        self.n = len(docs)

    def terms(self, text) -> list[str]:
        return [t for t in tokens(text) if t not in self.stop]

    def score(self, text) -> np.ndarray:
        ids = sorted({self.vocab[t] for t in self.terms(text) if t in self.vocab})
        if not ids:
            return np.zeros(self.n, np.float32)
        return np.asarray(self.matrix[:, ids].sum(axis=1)).ravel().astype(np.float32)


# ---------------------------------------------------------------------------
# Evaluation: does a retrieved case carry the gold diagnosis?
# ---------------------------------------------------------------------------
def dx_tokens(text) -> frozenset:
    return frozenset(content_tokens(expand_abbreviations(str(text or ""))))


GENERIC_HEADS = {"tumor", "lesion", "disease", "syndrome", "cyst", "disorder"}   # kept: NET is not NEC
EPITHELIAL_HEADS = {"carcinoma", "adenocarcinoma", "cancer"}                    # named by their organ
EXTENT_WORDS = set(STAGE_WORDS) | {"metastase", "metastasis", "recurrence", "relapse", "relapsed", "multifocal",
                                   "extensive", "component", "involvement", "spread"}
# Differentiation, grade, behaviour, invasion, course: two different values on one axis are two diagnoses
# ("well-differentiated" vs "dedifferentiated liposarcoma"). (values, word the axis needs on that side)
QUALIFIER_AXES = [({"well", "moderately", "poorly", "dedifferentiated", "undifferentiated"}, None),
                  ({"low", "high", "intermediate"}, "grade"), ({"benign", "malignant", "borderline"}, None),
                  ({"situ", "invasive"}, None), ({"acute", "chronic", "subacute"}, None)]
# Concepts too broad to make their members relatives: "Carcinoma" holds clear cell and small cell carcinoma
UMBRELLA_NAMES = {"Carcinoma", "Neoplasms", "Neoplasms by Histologic Type", "Neoplasms, Glandular and Epithelial",
                  "Neoplasms, Connective and Soft Tissue", "Neoplasms, Connective Tissue", "Neoplasms, Germ Cell and Embryonal",
                  "Neoplasms, Nerve Tissue", "Neoplasms, Vascular Tissue", "Neoplasms, Muscle Tissue",
                  "Neoplasms, Adipose Tissue", "Neoplasms, Fibrous Tissue", "Infections", "Inflammation", "Disease",
                  "Syndrome", "Pathologic Processes"}
_SITE_WORDS = None
_DISEASE_WORD = re.compile(r"(?:oma|omatosis|osis|itis|emia|pathy|plasia)$")


def site_lexicon() -> set:
    """Organ words and adjectives (stomach, gastric, anal, nodal ...) from the MeSH linker's tables."""
    global _SITE_WORDS
    if _SITE_WORDS is None:
        from .mesh import SINGLE_SITES, SITE_ADJECTIVES, SITE_PHRASES
        words = set(SITE_ADJECTIVES) | {w for v in SITE_ADJECTIVES.values() for w in tokens(v)}
        words |= {w for k, v in SITE_PHRASES for w in tokens(k) + tokens(v.replace("_", " "))} | set(SINGLE_SITES)
        words |= set(tokens(
            "lung liver kidney stomach colon rectum skin breast bone brain ovary uterus cervix endometrium endometrial "
            "testis prostate bladder thyroid pancreas spleen heart esophagus duodenum jejunum ileum appendix "
            "appendiceal gallbladder orbit eye nose mouth tongue larynx pharynx parotid mandible maxilla tibia femur "
            "humerus spine vertebra pleura peritoneum mediastinum anal anus canal vulva vagina penis scrotum adrenal "
            "pituitary gland lymph node nodes soft tissue cecum sigmoid ileocecal paratesticular sinonasal nasopharynx "
            "nasopharyngeal oropharynx palate lip gum sinus chest wall abdomen abdominal pelvis pelvic thigh leg arm "
            "hand foot finger toe scalp face neck head buttock groin axilla axillary inguinal cervical thoracic lumbar "
            "sacral intracranial spinal cord cerebellum meninges meningeal choroid retina conjunctiva eyelid ear "
            "mammary hepatic renal pulmonary bronchial bronchus trachea tracheal pericardium pericardial myocardium "
            "omentum mesentery mesenteric retroperitoneum retroperitoneal ureter urethra urethral fallopian tube "
            "seminal vesicle vesicles epididymis spermatic cord"))
        _SITE_WORDS = words
    return _SITE_WORDS


def disease_parts(text) -> list[str]:
    """The diseases a diagnosis names, main one first; fragments that name no disease stay with the one before
    ("Lymphoma, diffuse large B-cell" is one; "NEC with a urothelial carcinoma component" is two)."""
    out = []
    for p in (q.strip() for q in _split_parts(str(text or ""))):
        if not p:
            continue
        if out and not (_DISEASY.search(p) or _all_abbreviations(p)):
            out[-1] = f"{out[-1]}, {p}"
        else:
            out.append(p)
    return out or [str(text or "")]


def _norm(t: str) -> str:
    return "tumor" if t == "neoplasm" else t


class DiagnosisMatcher:
    """explain() -> (level, rule): 2 = same diagnosis, 1 = related, 0 = other.

    Same (a pathologist would mark the retrieved diagnosis correct for the question):
      same_mesh           the main diagnoses share a specific MeSH concept (exact, unordered or fuzzy link)
      same_words          the retrieved main diagnosis holds every content word of the gold, and its head when
                          that is a generic word (a neuroendocrine tumour is not a neuroendocrine carcinoma)
      more_specific_mesh  the retrieved concept sits below the gold's specific concept (T-cell lymphoma for NHL)
      same_entity         both land on one concept and differ only in site or extent words (DLBCL of the stomach
                          and of the anal canal), except a carcinoma at another organ, or only a broad head
    none of them when the two state different values of one qualifier (QUALIFIER_AXES).
    Related:
      qualifier_conflict  same otherwise, but a different differentiation, grade, behaviour, invasion or course
      secondary_part      one matches only a secondary part of the other ("NEC with a urothelial carcinoma component")
      mesh_near           the same concept or one or two IS_A steps apart (never through an umbrella concept such
                          as Carcinoma reached by a `general` link)
      mesh_sibling        children of one parent at tree depth >= 3 that is not an umbrella
      broader_name        the gold holds every content word of the retrieved diagnosis
      shared_root         disease words sharing a stem of 7 letters (leiomyomatosis, leiomyosarcoma)
      loose_name          the retrieved diagnosis names the gold by the masking rule
    """

    def __init__(self, kb: KnowledgeBase, vocab=None, min_sibling_depth: int = 3, site_linker=None):
        self.kb, self.vocab, self.min_sibling_depth, self.site_linker = kb, vocab, min_sibling_depth, site_linker
        self._parents, self._anc, self._info, self._sites = {}, {}, {}, {}
        self.tok = {c: dx_tokens(t) for c, t in kb.text.items()}
        by_ui, by_tok, by_node, by_anc = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
        for c in kb.ids:
            info = self.case_info(c)
            for u in info["spec_main"]:
                by_ui[u].add(c)
                for a in self.ancestors(u):
                    by_anc[a].add(c)
            for u in info["nodes_main"]:
                by_node[u].add(c)
            for t in info["full_main"]:
                by_tok[t].add(c)
        self.by_ui, self.by_tok, self.by_node, self.by_anc = by_ui, by_tok, by_node, by_anc

    # -- MeSH helpers -------------------------------------------------------------------------------------
    def parents(self, ui) -> set:
        if ui not in self._parents:
            self._parents[ui] = set(self.vocab.parents(ui)) if self.vocab is not None and ui else set()
        return self._parents[ui]

    def ancestors(self, ui) -> set:
        if ui not in self._anc:
            out, todo = set(), list(self.parents(ui))
            while todo:
                u = todo.pop()
                if u not in out:
                    out.add(u)
                    todo += list(self.parents(u))
            self._anc[ui] = out
        return self._anc[ui]

    def near(self, ui) -> tuple[set, set]:
        """(parents and grandparents of ui, its parents deep enough in the tree to make siblings related)."""
        p1 = self.parents(ui)
        p2 = set().union(*(self.parents(p) for p in p1)) if p1 else set()
        deep = {p for p in p1 if self.vocab is not None and self.vocab.depth(p) >= self.min_sibling_depth
                and not self.umbrella(p)}
        return p1 | p2, deep

    def umbrella(self, ui) -> bool:
        name = (self.vocab.name.get(ui) if self.vocab is not None else None) or self.kb.node_name.get(ui, "")
        return name in UMBRELLA_NAMES or (self.vocab is not None and 0 < self.vocab.depth(ui) <= 2)

    # -- text helpers --------------------------------------------------------------------------------------
    def sites(self, text) -> set:
        """Site words in a diagnosis: the lexicon, and phrases the MeSH anatomy linker links exactly."""
        if text not in self._sites:
            toks = tokens(text)
            out = {t for t in toks if t in site_lexicon()}
            if self.site_linker is not None:                 # exact or word-order matches only: dictionary lookups
                lk = self.site_linker
                for n in (3, 2, 1):
                    for i in range(len(toks) - n + 1):
                        if lk._lookup(lk._prepare(" ".join(toks[i:i + n]))):
                            out |= set(toks[i:i + n])
            self._sites[text] = out
        return self._sites[text]

    def _describe(self, text, links) -> dict:
        """Words, parts, head, sites and qualifiers of a diagnosis; links: [(concept, method, part)]."""
        text = str(text or "")
        parts = [expand_abbreviations(p) for p in disease_parts(text)]
        main = parts[0]
        core = re.split(r"\s+(?:of|in|with|arising|involving|affecting|at)\s+|[(,;]", main)[0]
        head_toks = [_norm(t) for t in tokens(core)]
        head = head_toks[-1] if head_toks else None

        def req(p):
            h = [_norm(t) for t in tokens(re.split(r"\s+(?:of|in|with|arising|involving|affecting|at)\s+|[(,;]", p)[0])]
            return frozenset(content_tokens(p)) | ({h[-1]} if h and h[-1] in GENERIC_HEADS else set())
        main_links = [(u, m) for u, m, pt in links if not (pt == pt) or pt == 0]       # NaN or 0: the main part
        other_links = [(u, m) for u, m, pt in links if pt == pt and pt != 0]
        all_toks = set(tokens(expand_abbreviations(text)))
        return {
            "text": text, "head": head, "req": req(main), "req_parts": [req(p) for p in parts],
            "content_main": frozenset(content_tokens(main)),
            "full_main": frozenset(_norm(t) for t in tokens(main)),
            "full_parts": [frozenset(_norm(t) for t in tokens(p)) for p in parts],
            "spec_main": {u for u, m in main_links if m in SPECIFIC_LINKS},
            "spec_other": {u for u, m in other_links if m in SPECIFIC_LINKS},
            "nodes_main": {u for u, _ in main_links}, "nodes_all": {u for u, _, _ in links},
            "general_main": {u for u, m in main_links if m not in SPECIFIC_LINKS},
            "site": self.sites(main),
            "qual": [frozenset(v & all_toks) if (need is None or need in all_toks) else frozenset()
                     for v, need in QUALIFIER_AXES],
        }

    def case_info(self, case_id) -> dict:
        if case_id not in self._info:
            self._info[case_id] = self._describe(self.kb.text.get(case_id, ""), self.kb.dx_links.get(case_id, []))
        return self._info[case_id]

    def gold(self, record) -> dict:
        g = record["gold"]
        concepts = g.get("concepts") or []
        links = [(c["mesh_ui"], c.get("method"), float(i)) for i, c in enumerate(concepts) if c.get("mesh_ui")]
        info = self._describe(g["final_diagnosis"], links)
        alls = {u for u, _, _ in links}
        up, deep = set(), set()
        for u in alls:
            a, d = self.near(u)
            up |= a
            deep |= d
        try:
            profile = diagnosis_profile(g["final_diagnosis"], g.get("primary_site"), "")
        except Exception:                                   # a profile is a nicety for the loose rule
            profile = None
        info.update({"specific": {u for u, m, _ in links if m in SPECIFIC_LINKS}, "all": alls, "up": up, "deep": deep,
                     "tok": dx_tokens(g["final_diagnosis"]), "profile": profile,
                     # a general link onto an umbrella says little: its members are not the gold's relatives
                     "near_ok": {u for u in alls if not (u in info["general_main"] and self.umbrella(u))}})
        return info

    # -- the rules ---------------------------------------------------------------------------------------------
    def _same_entity(self, g: dict, c: dict) -> bool:
        shared = {u for u in c["nodes_main"] & g["nodes_main"] if not self.umbrella(u)}
        if not shared:
            return False
        if c["content_main"] - g["content_main"] - c["site"] - EXTENT_WORDS:
            return False                                    # the retrieved one adds a subtype
        core = c["content_main"] - c["site"] - EXTENT_WORDS
        if core <= BROAD_HEADS and g["content_main"] - g["site"] - EXTENT_WORDS - core:
            return False                                    # just "carcinoma" for a named type
        if g["head"] in EPITHELIAL_HEADS and g["site"] - c["full_main"] - c["site"]:
            return False                                    # a carcinoma of another organ is another disease
        return True

    def _same_rule(self, g: dict, c: dict) -> str:
        if g["spec_main"] & c["spec_main"]:
            return "same_mesh"
        if g["req"] and g["req"] <= c["full_main"]:
            return "same_words"
        if g["spec_main"] and any(g["spec_main"] & self.ancestors(u) for u in c["spec_main"]):
            return "more_specific_mesh"
        if self._same_entity(g, c):
            return "same_entity"
        return ""

    def explain(self, gold: dict, case_id: str, deep: bool = True) -> tuple[int, str]:
        return self._explain(gold, self.case_info(case_id), self.tok.get(case_id, frozenset()),
                             self.kb.text.get(case_id), deep)

    def explain_text(self, gold: dict, text, links=(), deep: bool = True) -> tuple[int, str]:
        """The same rules for any diagnosis text (an answer), with its MeSH links [(concept, method, part)]."""
        if not text or not str(text).strip():
            return 0, ""
        return self._explain(gold, self._describe(text, list(links)), dx_tokens(text), str(text), deep)

    def _explain(self, gold: dict, c: dict, ct: frozenset, text, deep: bool) -> tuple[int, str]:
        rule = self._same_rule(gold, c)
        conflict = any(a and b and not (a & b) for a, b in zip(gold["qual"], c["qual"]))
        if rule and not conflict:
            return 2, rule
        if not deep:
            return 0, ""
        if rule:
            return 1, "qualifier_conflict"
        if (gold["req"] and any(gold["req"] <= p for p in c["full_parts"][1:])) or gold["spec_main"] & c["spec_other"] \
                or any(r and r <= c["full_main"] for r in gold["req_parts"][1:]) or gold["spec_other"] & c["spec_main"]:
            return 1, "secondary_part"
        nodes = c["nodes_all"]
        if {u for u in nodes & gold["all"] if not self.umbrella(u)} or nodes & gold["up"]:
            return 1, "mesh_near"
        near = [self.near(u) for u in nodes]
        if any(up & gold["near_ok"] for up, _ in near):
            return 1, "mesh_near"
        if any(d & gold["deep"] for _, d in near):
            return 1, "mesh_sibling"
        if ct and ct <= gold["tok"]:
            return 1, "broader_name"
        roots_g = {t for t in gold["tok"] if len(t) >= 8 and _DISEASE_WORD.search(t)}
        roots_c = {t for t in ct if len(t) >= 8 and _DISEASE_WORD.search(t)}
        if any(x != y and x[:7] == y[:7] for x in roots_g for y in roots_c):
            return 1, "shared_root"
        if self.names_gold(gold, text, loose_only=True):
            return 1, "loose_name"
        return 0, ""

    def same(self, gold: dict, case_id: str) -> bool:
        return self.explain(gold, case_id, deep=False)[0] == 2

    def level(self, gold: dict, case_id: str) -> int:
        return self.explain(gold, case_id)[0]

    def names_gold(self, gold: dict, text, loose_only: bool = False) -> bool:
        """A free-text diagnosis names the gold: all its content words, or the masking rule."""
        if not text or not str(text).strip():
            return False
        if not loose_only and gold["tok"] and gold["tok"] <= dx_tokens(text):
            return True
        if gold["profile"] is None:
            return False
        try:
            return bool(names_diagnosis(str(text), gold["profile"]))
        except Exception:                                   # a profile is a nicety for the loose rule
            return False

    def in_kb(self, gold: dict) -> bool:
        """Some knowledge-base case has the same diagnosis (the ceiling of a `same` hit)."""
        cands = set()
        for u in gold["spec_main"]:
            cands |= self.by_ui.get(u, set()) | self.by_anc.get(u, set())
        for u in gold["nodes_main"]:
            cands |= self.by_node.get(u, set())
        req = sorted(gold["req"], key=lambda t: len(self.by_tok.get(t, ())))
        if req:
            hit = set(self.by_tok.get(req[0], ()))
            for t in req[1:]:
                hit &= self.by_tok.get(t, set())
            cands |= hit
        return any(self.same(gold, c) for c in sorted(cands))


def words_visible(diagnosis, visible_text) -> bool:
    """Every content word of a diagnosis (as written or spelled out) occurs in the visible text."""
    seen = set(tokens(visible_text))
    forms = [frozenset(content_tokens(str(diagnosis or ""))), dx_tokens(diagnosis)]
    return any(f and f <= seen for f in forms)


# ---------------------------------------------------------------------------
# Fusion tuning (offline, from the stored lists)
# ---------------------------------------------------------------------------
def rank_tensor(lists_by_question: list[dict], names: list[str], same_by_question: list[set]):
    """(ranks, same, ids): ranks[q, l, c] = 1-based rank of candidate c in list l of question q (0 = absent);
    same[q, c] = candidate c has the gold diagnosis. Candidates per question are sorted by id, so ties
    break as in `fuse`."""
    cand = [sorted({c for n in names for c in lq.get(n, [])}, key=str) for lq in lists_by_question]
    width = max((len(c) for c in cand), default=0) or 1
    ranks = np.zeros((len(cand), len(names), width), np.int32)
    same = np.zeros((len(cand), width), bool)
    for qi, (lq, cs, sq) in enumerate(zip(lists_by_question, cand, same_by_question)):
        pos = {c: i for i, c in enumerate(cs)}
        for li, n in enumerate(names):
            for r, c in enumerate(lq.get(n, []), 1):
                ranks[qi, li, pos[c]] = r
        same[qi, [pos[c] for c in cs if c in sq]] = True
    return ranks, same, cand


def rrf_terms(ranks: np.ndarray, k: int) -> np.ndarray:
    """1 / (k + rank), 0 where absent (computed once per k when many weights are tried)."""
    return np.where(ranks > 0, 1.0 / (k + np.maximum(ranks, 1)), 0.0).astype(np.float32)


def fused_hits(ranks: np.ndarray, same: np.ndarray, weights, k: int, depth: int = 10,
               inv: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per question: hit within the first `depth` of the RRF list, and the reciprocal rank of the first hit
    (0 if none), for one weight vector and k. Mirrors `fuse` without demotion or the cap."""
    w = np.asarray(weights, np.float32)
    inv = rrf_terms(ranks, k) if inv is None else inv
    score = np.einsum("l,qlc->qc", w, inv)
    active = ((ranks > 0) & (w > 0)[None, :, None]).any(axis=1)    # padding, or only in lists weighted 0
    score = np.where(active, score, -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")[:, :depth]
    ok = np.take_along_axis(score, order, 1) > -np.inf
    hit = np.take_along_axis(same, order, 1) & ok
    first = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    return hit.any(axis=1), np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)


def first_hit(levels: list[int], need: int) -> int | None:
    """1-based rank of the first entry at or above the level, or None."""
    for i, lv in enumerate(levels, 1):
        if lv >= need:
            return i
    return None


LEVELS = {"other": 0, "related": 1, "same": 2}


def cohen_kappa(a, b, weights: str | None = None, k: int = 3) -> float:
    """Cohen's kappa between two raters' levels 0..k-1; weights None (unweighted) or "linear"."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if not len(a):
        return float("nan")
    obs = np.zeros((k, k))
    np.add.at(obs, (a, b), 1)
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    i, j = np.indices((k, k))
    w = np.abs(i - j) / (k - 1) if weights == "linear" else (i != j).astype(float)
    den = (w * exp).sum()
    return float(1 - (w * obs).sum() / den) if den else float("nan")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
