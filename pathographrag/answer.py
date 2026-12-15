"""Step 11: answer a benchmark question with a diagnosis, citing the evidence it rests on.

The model reads the masked question (visible sentences [S#] and captions [C#]) and, in the retrieval
conditions, an evidence pack of similar past cases [E#] from the knowledge base: each with its
diagnosis, site, marker results, microscopic findings and the excerpt of its text that best matches the
question. It names one final diagnosis, up to three alternatives and the evidence for it, each piece
quoted from a numbered source. Conditions:

    none          the question alone (what the model knows by itself)
    bm25          past cases from BM25 over text: a conventional text RAG
    fused         past cases from the fused graph, image, BM25 and dense retrieval (PathoGraphRAG)
    bm25_revise   a second opinion: the bm25 cases with the model's own answer to the question alone, to be
    fused_revise  kept unless this patient's findings, checked against the past cases, point elsewhere

and, as a published-style baseline with knowledge instead of cases (step 13):

    know          passages from medical textbooks (the MedRAG Textbooks corpus), found by BM25 and MedCPT
    know_revise   the same passages as a second opinion

A rule-based verifier checks every citation: the source exists in the prompt and the quote is found in
it (exactly or approximately). Scoring uses the same DiagnosisMatcher as retrieval.
"""
from __future__ import annotations

import hashlib
import math
import re

from .diagnosis import tokens
from .extract import quote_match
from .retrieval import CAPTION_HIDDEN

ANSWER_SYSTEM = """You are a consultant pathologist. You get a published case report whose final diagnosis has been withheld: every word that named it was replaced by [diagnosis withheld], and some captions were withheld entirely. Sentences are numbered [S1], [S2], ... and figure captions [C1], [C2], ...
In some questions you also get similar past cases from a case library, numbered [E1], [E2], ..., most similar first, each with its confirmed diagnosis. They are look-alikes found by text, images and marker results; their diagnoses may or may not be this patient's. Use them as reference, never as the answer by themselves: the question's own findings decide.

Give:
- diagnosis: the single most likely final diagnosis for this patient, as specific as the evidence allows (entity, and subtype or site when supported), in standard pathology terms. Never "[diagnosis withheld]", never "unknown".
- differential: up to three other diagnoses still worth considering, most likely first.
- confidence: high, medium or low.
- evidence: up to six points that support the diagnosis, each with the source it comes from (S#, C# or E#) and a short exact quote copied from that source.
- past_cases_used: the E numbers whose diagnosis or features shaped your answer (empty if none or none given)."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "differential": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "evidence": {"type": "array", "maxItems": 6, "items": {
            "type": "object",
            "properties": {"source": {"type": "string"}, "quote": {"type": "string"}, "point": {"type": "string"}},
            "required": ["source", "quote", "point"], "additionalProperties": False}},
        "past_cases_used": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["diagnosis", "differential", "confidence", "evidence", "past_cases_used"],
    "additionalProperties": False,
}
CONDITIONS = ("none", "bm25", "fused", "bm25_revise", "fused_revise")
KNOWLEDGE_CONDITIONS = ("know", "know_revise")
ALL_CONDITIONS = CONDITIONS + KNOWLEDGE_CONDITIONS
REVISE_NOTE = ("Keep this diagnosis unless this patient's own findings, checked against the past cases, clearly point "
               "to another one. A past case's diagnosis counts as evidence only where its features match this "
               "patient's; resemblance alone is not enough.")

# The knowledge baseline: the same task, schema and second opinion, with textbook passages in place of past cases.
# Only the paragraph about the evidence and the words naming it differ from ANSWER_SYSTEM.
KNOW_SYSTEM = ANSWER_SYSTEM.split("\n", 1)[0] + """
In some questions you also get passages from medical textbooks, numbered [E1], [E2], ..., most relevant first. They were found by matching this case's text; they describe diseases in general, not this patient, and the disease a passage describes may or may not be this patient's. Use them as reference, never as the answer by themselves: the question's own findings decide.

Give:
- diagnosis: the single most likely final diagnosis for this patient, as specific as the evidence allows (entity, and subtype or site when supported), in standard pathology terms. Never "[diagnosis withheld]", never "unknown".
- differential: up to three other diagnoses still worth considering, most likely first.
- confidence: high, medium or low.
- evidence: up to six points that support the diagnosis, each with the source it comes from (S#, C# or E#) and a short exact quote copied from that source.
- past_cases_used: the E numbers of the passages that shaped your answer (empty if none or none given)."""
KNOW_HEADER = "Reference passages from medical textbooks (most relevant first):"
KNOW_NONE = "No reference passages are given for this question."
KNOW_REVISE_NOTE = ("Keep this diagnosis unless this patient's own findings, checked against the reference passages, "
                    "clearly point to another one. A passage counts as evidence only where what it describes matches "
                    "this patient's findings; that it names a disease is not enough.")


def base_condition(condition: str) -> str:
    """The retrieval list a condition shows: bm25_revise shows the bm25 cases."""
    return condition[: -len("_revise")] if condition.endswith("_revise") else condition


def is_knowledge(condition: str) -> bool:
    """A condition that shows textbook passages rather than past cases."""
    return base_condition(condition) == "know"


def system_for(condition: str) -> str:
    return KNOW_SYSTEM if is_knowledge(condition) else ANSWER_SYSTEM


def passage_line(title, content, max_chars: int = 1000) -> str:
    """A textbook passage for the prompt: "Pathology Robbins: <text>"."""
    return f"{str(title or '').replace('_', ' ').strip()}: {_clip(content, max_chars)}"
_SRC = re.compile(r"\b([SCE])\s*(\d+)\b", re.I)


# ---------------------------------------------------------------------------
# The question
# ---------------------------------------------------------------------------
def question_sources(record, max_chars: int = 30000) -> tuple[dict, bool]:
    """{"S3": text, "C1": caption, ...} in reading order, and whether the text was cut at max_chars.
    Withheld captions are left out; a caption shared by several images appears once."""
    out, total, cut = {}, 0, False
    for s in record["query"]["sentences"]:
        t = str(s["text"])
        if total + len(t) > max_chars:
            cut = True
            break
        out[f"S{int(s['sent_id'])}"] = t
        total += len(t) + 1
    caps = [str(im.get("caption") or "").strip() for im in record["query"]["images"]]
    for i, c in enumerate((c for c in dict.fromkeys(caps) if c and c != CAPTION_HIDDEN), 1):
        out[f"C{i}"] = c
    return out, cut


def _clip(text, n: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


# ---------------------------------------------------------------------------
# The evidence pack
# ---------------------------------------------------------------------------
class EvidenceBuilder:
    """Describes knowledge-base cases for the prompt from the step 7 tables."""

    def __init__(self, graph: dict, case_markers, excerpt_chars: int = 450, max_markers: int = 14,
                 max_findings: int = 5):
        N, E = graph["nodes"], graph["edges"]
        case = N["Case"].set_index("case_id")
        self.dx = case["final_diagnosis"].to_dict()
        self.site = case["primary_site"].to_dict() if "primary_site" in case else {}
        self.age = case["age"].to_dict() if "age" in case else {}
        self.sex = case["gender"].to_dict() if "gender" in case else {}
        cm = case_markers[case_markers["result"].isin(["positive", "negative"])]
        self.markers = {c: list(zip(g["marker"], g["result"])) for c, g in cm.groupby("case_id")}
        ftext = dict(zip(N["Finding"]["finding"], N["Finding"]["text"])) if "Finding" in N else {}
        hf = E.get("HAS_FINDING")
        self.findings = {} if hf is None else {c: list(dict.fromkeys(ftext.get(k, k) for k in g["dst"]))
                                               for c, g in hf.groupby("src")}
        ch = N["Chunk"].sort_values(["case_id", "order"]) if "Chunk" in N else None
        self.chunks = {} if ch is None else {c: list(g["text"]) for c, g in ch.groupby("case_id")}
        self.excerpt_chars, self.max_markers, self.max_findings = excerpt_chars, max_markers, max_findings
        self._toks: dict = {}

    def excerpt(self, case_id, question_tokens: set) -> str:
        """The chunk sharing most words with the question (length-normalised)."""
        if case_id not in self._toks:
            self._toks[case_id] = [set(tokens(t)) for t in self.chunks.get(case_id, [])]
        best, score = "", -1.0
        for t, toks in zip(self.chunks.get(case_id, []), self._toks[case_id]):
            s = len(toks & question_tokens) / math.sqrt(len(toks) or 1)
            if s > score:
                best, score = t, s
        return _clip(best, self.excerpt_chars)

    def describe(self, case_id, question_markers: dict, question_tokens: set, compare: bool = False) -> str:
        """compare: also say which marker results are the same as the question's and which are opposite
        (the graph's marker edges, made explicit for the model)."""
        mk = self.markers.get(case_id, [])
        shared = [m for m in mk if m[0] in question_markers]       # the markers the question also reports first
        mk = shared + [m for m in mk if m not in shared]
        sign = {"positive": "+", "negative": "-"}
        marks = ", ".join(f"{m}{sign[r]}" for m, r in mk[: self.max_markers])
        same = [f"{m}{sign[r]}" for m, r in shared if question_markers.get(m) == r]
        opposite = [f"{m}{sign[r]} (this patient {m}{sign[question_markers[m]]})" for m, r in shared
                    if question_markers.get(m) in sign and question_markers.get(m) != r]
        finds = "; ".join(_clip(f, 80) for f in self.findings.get(case_id, [])[: self.max_findings])
        who = ", ".join(str(x) for x in (self.age.get(case_id), self.sex.get(case_id))
                        if x is not None and str(x) not in ("", "nan", "None"))
        parts = [f"Diagnosis: {_clip(self.dx.get(case_id), 160)}"]
        site = self.site.get(case_id)
        if isinstance(site, str) and site.strip():
            parts.append(f"Site: {_clip(site, 60)}")
        if who:
            parts.append(f"Patient: {who}")
        if marks:
            parts.append(f"Markers: {marks}")
        if compare and (same or opposite):
            parts.append("Markers as in this patient: " + (", ".join(same) or "none"))
            parts.append("Markers opposite to this patient: " + (", ".join(opposite) or "none"))
        if finds:
            parts.append(f"Findings: {finds}")
        ex = self.excerpt(case_id, question_tokens)
        if ex:
            parts.append(f'Excerpt: "{ex}"')
        return " | ".join(parts)


def diagnosis_summary(case_ids: list, key_of: dict, text_of: dict) -> str:
    """One line grouping the past cases by diagnosis (the knowledge base's diagnosis key), most cases first:
    "solitary fibrous tumour (E1, E4); hemangiopericytoma (E2)"."""
    groups: dict = {}
    for i, c in enumerate(case_ids, 1):
        groups.setdefault(key_of.get(c, c), []).append((i, c))
    order = sorted(groups.values(), key=lambda g: (-len(g), g[0][0]))
    return "; ".join(f"{_clip(text_of.get(g[0][1]), 80)} ({', '.join(f'E{i}' for i, _ in g)})" for g in order)


PAST_HEADER = {
    "plain": "Similar past cases (most similar first):",
    "structured": ("Similar past cases (most similar first). Each lists its marker results as in this patient and "
                   "opposite to this patient; a case whose markers are opposite to this patient's is unlikely to share "
                   "its diagnosis, and a diagnosis shared by several look-alikes is not proof either: check it against "
                   "this patient's own findings."),
}


def build_prompt(record, sources: dict, evidence: dict, cut: bool, summary: str | None = None,
                 fmt: str = "plain", first: tuple | None = None, knowledge: bool = False) -> str:
    """The user message: the question, then the past cases if any (fmt: plain or structured; structured adds
    the diagnosis summary line). first: (diagnosis, differential) of the model's own answer to the question
    alone, for a second opinion: it is shown after the past cases, to be kept unless they clearly argue
    against it. knowledge: the evidence is textbook passages (the step 13 baseline), named as such; the
    prompts of the case conditions are unchanged."""
    who = ", ".join(str(record.get(k)) for k in ("age", "gender") if record.get(k) not in (None, "", "nan"))
    lines = ["Question case" + (f" (patient: {who})" if who else "") + ":"]
    lines += [f"[{k}] {v}" for k, v in sources.items() if k.startswith("S")]
    if cut:
        lines.append("[the rest of the text is cut for length]")
    caps = [(k, v) for k, v in sources.items() if k.startswith("C")]
    if caps:
        lines += ["", "Figure captions:"] + [f"[{k}] {v}" for k, v in caps]
    if evidence:
        lines += ["", KNOW_HEADER if knowledge else PAST_HEADER[fmt]]
        if fmt == "structured" and summary and not knowledge:
            lines.append(f"Their diagnoses: {summary}")
        lines += [f"[{k}] {v}" for k, v in evidence.items()]
    else:
        lines += ["", KNOW_NONE if knowledge else "No past cases are given for this question."]
    if first and first[0]:
        dx, diffs = first
        lines += ["", "Your first reading of this case, from the question alone:",
                  f"Diagnosis: {dx}" + (f"; differential: {', '.join(diffs)}" if diffs else ""),
                  KNOW_REVISE_NOTE if knowledge else REVISE_NOTE]
    return "\n".join(lines)


def prompt_key(case_id: str, condition: str, prompt: str) -> str:
    """Cache key: a changed prompt (new evidence, new masking) is a new request."""
    return f"{condition}:{case_id}:{hashlib.sha1(prompt.encode('utf-8')).hexdigest()[:12]}"


# ---------------------------------------------------------------------------
# Checking the answer
# ---------------------------------------------------------------------------
def source_id(value) -> str | None:
    m = _SRC.search(str(value or ""))
    return f"{m.group(1).upper()}{int(m.group(2))}" if m else None


def verify_citations(answer: dict, sources: dict, evidence: dict) -> dict:
    """Every evidence point: does its source exist, and is its quote in that source?"""
    pool = {**sources, **evidence}
    items = [e for e in (answer.get("evidence") or []) if isinstance(e, dict)]
    rows = []
    for e in items:
        sid = source_id(e.get("source"))
        text = pool.get(sid) if sid else None
        match = quote_match(e.get("quote"), text) if text else "none"
        rows.append({"source": sid, "exists": text is not None, "match": match})
    used = [source_id(x) for x in (answer.get("past_cases_used") or [])]
    n = len(rows)
    ok = sum(r["exists"] and r["match"] in ("exact", "approximate") for r in rows)
    return {"n_citations": n, "n_supported": ok, "n_missing_source": sum(not r["exists"] for r in rows),
            "all_supported": n > 0 and ok == n, "cites_question": any(r["exists"] and r["source"][0] in "SC" for r in rows),
            "past_cases_used": [u for u in used if u and u in evidence],
            "past_cases_unknown": [u for u in used if not (u and u in evidence)]}


def clean_diagnosis(text) -> str:
    """The answer's diagnosis without a leftover placeholder or a trailing explanation in brackets."""
    t = re.sub(r"\[diagnosis withheld\]", " ", str(text or ""), flags=re.I)
    return re.sub(r"\s+", " ", t).strip(" .;,")


def mcnemar(a, b) -> tuple[int, int, float]:
    """Paired binary outcomes: (a right and b wrong, b right and a wrong, exact two-sided p)."""
    x = sum(1 for u, v in zip(a, b) if u and not v)
    y = sum(1 for u, v in zip(a, b) if v and not u)
    n = x + y
    if not n:
        return x, y, 1.0
    k = min(x, y)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return x, y, min(1.0, 2 * p)
