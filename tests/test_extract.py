import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pathographrag import extract as EX  # noqa: E402
from pathographrag.llm import (  # noqa: E402
    LLMClient, LLMError, check_required, context_overflow, parse_json,
    repair_required, run_batch,
)
from pathographrag.markers import canonical_marker, implausible_marker, marker_type  # noqa: E402
from pathographrag.text_prep import make_chunks, prepare_cases, split_sentences  # noqa: E402


# ---------------------------------------------------------------------------
# Fake OpenAI-compatible server
# ---------------------------------------------------------------------------
MARKER_RE = re.compile(r"(positive|negative) for ([A-Za-z0-9\- ]+?)(?=[,.;)]| and |$)")


def fake_caption_answer(caption):
    markers = [{"marker": m.group(2).strip(), "result": m.group(1), "extent": None, "percent": None,
                "quote": m.group(0)} for m in MARKER_RE.finditer(caption)]
    if "Ki-67 30%" in caption:
        markers.append({"marker": "Ki-67", "result": "positive", "extent": None, "percent": 30, "quote": "Ki-67 30%"})
    return {"markers": markers, "stains": ["H&E"] if "H&E" in caption else [], "findings": [],
            "diagnosis": None, "site": None, "magnification": None,
            "describes_other_modality": "photograph" in caption.lower()}


def fake_case_answer(text):
    sents = dict(re.findall(r"\[S(\d+)\] (.*)", text))
    dx, dsent, markers = None, [], []
    for sid, s in sents.items():
        m = re.search(r"final diagnosis was ([a-z ]+)", s)
        if m:
            dx, dsent = m.group(1).strip(), [int(sid)]
        for mm in MARKER_RE.finditer(s):
            markers.append({"marker": mm.group(2).strip(), "result": mm.group(1), "extent": None, "percent": None,
                            "sentence": int(sid), "quote": mm.group(0)})
    return {"final_diagnosis": dx, "diagnosis_stated": dx is not None, "diagnosis_sentences": dsent + [999],
            "diagnosis_basis": "histopathology" if dx else None, "differential_diagnoses": [],
            "primary_site": None, "markers": markers, "findings": [{"text": "spindle cells", "sentence": 1}]}


LEAK_WORDS = ("pericytoma",)   # an old synonym the lexical masking cannot know; the fake checker catches it


def fake_leak_answer(text):
    """The step 9 leak check. Names the words of [S#] / [C#] lines that name the withheld diagnosis or a
    planted synonym; on a HINDSIGHT line it claims a finding (to be rejected); on a STUBBORN line it names
    the first remaining "-oma" word, so masking one word never repairs the case."""
    m = re.match(r"Withheld diagnosis: (.*)", text)
    dx = m.group(1).strip() if m else ""
    leaks = []
    for kind, i, line in re.findall(r"\[([SC])(\d+)\] (.*)", text):
        item = f"{kind}{i}"
        if "STUBBORN" in line:
            w = re.search(r"\b[a-z]+oma\b", line)
            if w:
                leaks.append({"item": item, "words": w.group(0)})
            continue
        if "HINDSIGHT" in line:
            leaks.append({"item": item, "words": "honeycomb change"})
        if dx and dx.lower() in line.lower():
            k = line.lower().index(dx.lower())
            leaks.append({"item": item, "words": line[k:k + len(dx)]})
        for w in LEAK_WORDS:
            hit = re.search(rf"\b\w*{w}\w*\b", line, re.I)
            if hit:
                leaks.append({"item": item, "words": hit.group(0)})
    return {"leaks": leaks}


def fake_gold_answer(text):
    """The step 9 gold check: the sentence saying "final diagnosis was X"; a sentence "It was later revised to Y"
    corrects it."""
    m = re.match(r"Recorded final diagnosis: (.*)", text)
    recorded = m.group(1).strip() if m else ""
    dx, sid = recorded, 1
    for i, line in re.findall(r"\[S(\d+)\] (.*)", text):
        hit = re.search(r"final diagnosis was ([a-z ]+)|later revised to ([a-z ]+)", line)
        if hit:
            dx, sid = (hit.group(1) or hit.group(2)).strip(), int(i)
    return {"final_diagnosis": dx, "sentence": sid, "same": dx == recorded}


def fake_judge_answer(text):
    """The step 9 judge: a phrase with an -oma word or the diagnosis itself names it, anything else is a finding."""
    m = re.match(r"Diagnosis: (.*)\nPhrase: (.*)", text)
    dx, phrase = (m.group(1).lower(), m.group(2).lower()) if m else ("", "")
    names = bool(re.search(r"oma\b", phrase)) or (dx and dx in phrase)
    return {"relation": "synonym" if names else "finding"}


def fake_answer(text):
    """Step 11: answer with the first past case's diagnosis (none given: a vague guess), quoting the first
    sentence; without past cases it also cites a source that is not in the prompt."""
    m = re.search(r"\[E1\] Diagnosis: (.+?)(?: \||$)", text, re.M)
    dx = m.group(1).strip() if m else "undifferentiated tumour"
    s = re.search(r"\[(S\d+)\] (.+)", text)
    ev = [{"source": s.group(1), "quote": s.group(2)[:40], "point": "seen in the case"}] if s else []
    ev.append({"source": "E1" if m else "S999", "quote": dx, "point": "a past case" if m else "made up"})
    return {"diagnosis": dx, "differential": ["leiomyoma"], "confidence": "medium", "evidence": ev,
            "past_cases_used": ["E1", "E42"] if m else []}


def fake_grade(text):
    """Step 12 judge: same when the answer is the reference (any case), related when they share a word of 5+
    letters, other otherwise."""
    ref = re.search(r"Reference diagnosis: (.*)", text)
    ans = re.search(r"Answer: (.*)", text)
    r, a = (ref.group(1).strip().lower() if ref else ""), (ans.group(1).strip().lower() if ans else "")
    if r and r == a:
        return {"grade": "same", "reason": "identical"}
    shared = {w for w in re.findall(r"[a-z]{5,}", r)} & {w for w in re.findall(r"[a-z]{5,}", a)}
    return {"grade": "related" if shared else "other", "reason": "shared word" if shared else "different"}


class FakeVLLM:
    """accepts: the one structured-output mode this server honours (others are rejected or ignored).

    small_schemas_only: a mode that only handles schemas without anyOf (like a limited grammar backend).
    max_model_len: reported by /v1/models and enforced the way vLLM does (400 with a token count; the
        fake counts 4 characters per token). min_tokens: real answers need at least this many tokens,
        otherwise they come back cut off with finish_reason "length".
    """

    def __init__(self, accepts="response_format", small_schemas_only=None, max_model_len=None, min_tokens=0):
        self.accepts, self.requests, self.lock = accepts, [], threading.Lock()
        self.small_schemas_only = small_schemas_only
        self.max_model_len, self.min_tokens = max_model_len, min_tokens
        server = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/version":
                    return self._send(200, {"version": "0.0-fake"})
                if self.path == "/v1/models" and server.max_model_len:
                    return self._send(200, {"data": [{"id": "fake", "max_model_len": server.max_model_len}]})
                self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with server.lock:
                    server.requests.append(body)
                if server.max_model_len:
                    n_prompt = sum(len(m["content"]) for m in body["messages"]) // 4
                    if n_prompt + body["max_tokens"] > server.max_model_len:
                        return self._send(400, {"error": (
                            f"This model's maximum context length is {server.max_model_len} tokens. However, you "
                            f"requested {n_prompt + body['max_tokens']} tokens ({n_prompt} in the messages, "
                            f"{body['max_tokens']} in the completion).")})
                used = ("response_format" if "response_format" in body else "structured_outputs"
                        if "structured_outputs" in body else "guided_json" if "guided_json" in body else "plain")
                if used == server.small_schemas_only and "anyOf" in json.dumps(body):
                    return self._send(400, {"error": "grammar backend: unsupported schema feature anyOf"})
                if used == server.small_schemas_only:
                    pass
                elif used == "response_format" and server.accepts != "response_format":
                    return self._send(400, {"error": "response_format json_schema not supported"})
                user = body["messages"][-1]["content"]
                if "FAILME" in user:
                    return self._send(400, {"error": "bad request"})
                enforced = used in (server.accepts, server.small_schemas_only)
                tiny = False
                if user.startswith("Say hello"):
                    blob = json.dumps(body)
                    tiny = "probe_token" in blob
                    if not enforced:
                        content = "Hello there!"
                    elif tiny:
                        content = json.dumps({"probe_token": "pathographrag-ok"})
                    elif '"grade"' in blob:
                        content = json.dumps(fake_grade(""))
                    elif '"past_cases_used"' in blob:
                        content = json.dumps(fake_answer(""))
                    elif '"same"' in blob and "final_diagnosis" in blob:
                        content = json.dumps(fake_gold_answer(""))
                    elif '"relation"' in blob:
                        content = json.dumps(fake_judge_answer(""))
                    elif '"leaks"' in blob:
                        content = json.dumps(fake_leak_answer(""))
                    elif "final_diagnosis" in blob:
                        content = json.dumps(fake_case_answer(""))      # an empty object of the case schema
                    else:
                        content = json.dumps(fake_caption_answer(""))
                elif not enforced:
                    content = "I think the caption shows a tumour."
                elif user.startswith("Recorded final diagnosis:"):
                    content = json.dumps(fake_gold_answer(user))
                elif user.startswith("Diagnosis:"):
                    content = json.dumps(fake_judge_answer(user))
                elif user.startswith("Withheld diagnosis:"):
                    content = json.dumps(fake_leak_answer(user))
                elif user.startswith("Caption:"):
                    content = json.dumps(fake_caption_answer(user))
                elif user.startswith("Reference diagnosis:"):
                    content = json.dumps(fake_grade(user))
                elif user.startswith("Question case"):
                    content = json.dumps(fake_answer(user))
                else:
                    content = json.dumps(fake_case_answer(user))
                if not tiny and body["max_tokens"] < server.min_tokens:
                    return self._send(200, {"choices": [{"message": {"content": content[: len(content) // 2]},
                                                         "finish_reason": "length"}]})
                self._send(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture()
def server(request):
    s = FakeVLLM(getattr(request, "param", "response_format"))
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Text preparation
# ---------------------------------------------------------------------------
def test_split_sentences_handles_abbreviations():
    t = ("A 45-year-old man (Dr. Smith's patient) had a mass. CT showed a 3.5 cm lesion (Fig. 1A). Culture grew "
         "S. aureus, i.e. infection. Tumour cells were positive for CD34 (Figure 2B).\n\nHe is well.")
    sents = [t[s:e] for s, e in split_sentences(t)]
    assert sents == ["A 45-year-old man (Dr. Smith's patient) had a mass.", "CT showed a 3.5 cm lesion (Fig. 1A).",
                     "Culture grew S. aureus, i.e. infection.", "Tumour cells were positive for CD34 (Figure 2B).",
                     "He is well."]
    assert split_sentences("") == [] and split_sentences(None) == []


def test_make_chunks_and_prepare_cases():
    assert make_chunks(["a b c"] * 7, max_words=100, max_sentences=3) == [(0, 2), (3, 5), (6, 6)]
    cases = pd.DataFrame({"case_id": ["C1"], "split": ["graph"],
                          "case_text": ["First sentence. The mass was resected (Figure 1). It recurred (Figure 1)."]})
    images = pd.DataFrame({"file": ["f1.webp", "f2.webp"], "case_id": ["C1", "C1"],
                           "case_substring": [["(Figure 1)"], []]})
    out = prepare_cases(cases, images)
    assert list(out["sentences"]["sent_id"]) == [1, 2, 3]
    refs = out["image_refs"]
    assert list(refs.loc[refs["file"] == "f1.webp", "sent_id"]) == [2, 3]
    assert not refs.loc[refs["file"] == "f2.webp", "resolved"].iloc[0]
    assert set(out["chunks"]["split"]) == {"graph"}


# ---------------------------------------------------------------------------
# Marker normalisation and parsing helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw,canon", [
    ("cytokeratin 7", "CK7"), ("CK-20", "CK20"), ("MIB-1", "Ki-67"), ("S-100 protein", "S100"), ("c-kit", "CD117"),
    ("AE1/AE3", "pan-CK"), ("smooth muscle actin", "SMA"), ("loss of INI1", "INI1"), ("PD-L1 (22C3)", "PD-L1"),
    ("CD1a", "CD1a"), ("CD3+", "CD3"), ("Desmin immunostaining", "desmin"), ("unknownmarker", "unknownmarker"),
])
def test_canonical_marker(raw, canon):
    assert canonical_marker(raw) == canon


@pytest.mark.parametrize("raw,canon,mtype", [
    ("PAS", "PAS", "histochemical"), ("periodic acid-Schiff", "PAS", "histochemical"),
    ("PAS-diastase", "PAS-D", "histochemical"), ("Masson's trichrome stain", "Masson trichrome", "histochemical"),
    ("May Grunwald-Giemsa [MGG", "MGG", "histochemical"), ("Grocott", "GMS", "histochemical"),
    ("Ziehl-Neelsen", "AFB stain", "histochemical"), ("Congo red staining", "Congo red", "histochemical"),
    ("HER2 FISH", "HER2", "ish"), ("EBV in situ hybridization", "EBER", "ish"), ("EBER-ISH", "EBER", "ish"),
    ("CD20", "CD20", "ihc"), ("ALK (D5F3)", "ALK", "ihc"),
])
def test_histochemical_and_ish_names(raw, canon, mtype):
    assert canonical_marker(raw) == canon
    assert marker_type(raw, canonical_marker(raw)) == mtype


def test_implausible_markers():
    assert implausible_marker("squamous cell carcinoma", "squamous cell carcinoma") == "looks_like_diagnosis_or_structure"
    assert implausible_marker("tumour cells", "tumour cells") == "looks_like_diagnosis_or_structure"
    assert implausible_marker("x", "the cells of the lesion were all strongly stained") == "too_long"
    assert implausible_marker("CD34", "CD34") is None and implausible_marker("PAS", "PAS") is None
    assert canonical_marker("FISH") == ""


@pytest.mark.parametrize("quote,text,level", [
    ("CK7+/CK20−", "Tumour cells were CK7+/CK20- on staining.", "exact"),
    ("positive for S-100 protein", "Cells were positive for S100 protein.", "exact"),
    ("CD20-negative", "The cells were CD20 negative.", "exact"),
    ("Ki67 index 30%", "The Ki-67 labelling index was about 30%.", "approximate"),
    ("strong nuclear STAT6", "Sections showed spindle cells in a collagenous stroma.", "none"),
    (None, "anything", "none"),
])
def test_quote_match(quote, text, level):
    assert EX.quote_match(quote, text) == level


@pytest.mark.parametrize("raw,basis", [
    ("Histopathological examination and immunohistochemistry", "histopathology"),
    ("fine-needle aspiration cytology", "cytology"), ("next-generation sequencing", "molecular"),
    ("MRI findings", "imaging"), ("clinical", "clinical"), (None, None), ("autopsy", "histopathology"),
])
def test_normalize_basis(raw, basis):
    assert EX.normalize_basis(raw) == basis


def test_more_marker_names_and_types():
    from pathographrag.markers import serology_test
    assert canonical_marker("Cytokeratin 7-8-18-19") == "CK7/8/18/19" and canonical_marker("CK 8/18") == "CK8/18"
    assert canonical_marker("CKpan") == canonical_marker("Pan-cheratin") == "pan-CK"
    assert canonical_marker("Oligo2") == "OLIG2" and canonical_marker("EBV-encoded RNA") == "EBER"
    assert marker_type("IDH mutation", "IDH mutation") == "molecular"
    assert marker_type("1p/19q co-deletion", "1p/19q co-deletion") == "molecular"
    assert marker_type("IDH1 R132H", "IDH1 R132H") == "ihc"
    assert marker_type("BAC clone RP11-63M2", "BAC clone RP11-63M2") == "ish"
    assert implausible_marker("not_stated", "not_stated") == "empty_name"
    assert implausible_marker("fluorescence", "fluorescence") == "generic_name"
    assert implausible_marker("myeloid or T-cell markers", "myeloid or T-cell markers") == "generic_name"
    assert implausible_marker("E", "E") == "too_short"
    assert serology_test("anti-Dsg3", "anti-Dsg3 antibodies (203.2 U/ml)")
    assert serology_test("antinuclear") and serology_test("IgG4", "serum IgG4 was 300 mg/dl")
    assert not serology_test("anti-CD20", "anti-CD20 staining") and not serology_test("IgG4", "IgG4-positive plasma cells")


def test_quote_with_ellipsis():
    text = "Anti-BP 180 antibodies, and anti-BP 230 antibodies were undetectable."
    assert EX.quote_match("anti-BP 180 antibodies...undetectable", text) == "exact"
    assert EX.quote_match("anti-BP 180 antibodies \u2026 positive", text) == "none"


def test_diagnosis_sentence_check():
    from pathographrag import diagnosis as D
    assert D.abbreviations("A gastrointestinal stromal tumor (GIST) and signet-ring cell (SRC) carcinoma; "
                           "computed tomography (CT).") == [("GIST", "gastrointestinal stromal tumor"),
                                                            ("SRC", "signet-ring cell"), ("CT", "computed tomography")]
    s = {3: "A gastrointestinal stromal tumor (GIST) was suspected.",
         8: "CT revealed a massive tumor near the splenic hilum of the stomach.",
         10: "Fine needle aspiration confirmed a spindle cell tumour, GIST.",
         12: "Gastrointestinal bleeding stopped.", 20: "Gastrointestinal stromal tumours are rare."}
    r = D.check_diagnosis_sentences(s, [8, 10], "GIST", "stomach")
    assert r["kept"] == [10] and r["removed"] == [8] and r["mentions"] == [3, 10, 20] and r["mask"] == [3, 10, 20]
    s = {39: "The neoplastic cells exhibited scant cytoplasm.", 41: "In the right ovary, a teratoma was found.",
         44: "The definite diagnosis was teratoma of the right ovary, GCT of the left ovary, and open-cervix pyometra.",
         30: "A granulosa cell tumor (GCT) was in the left ovary.", 31: "The cervix was open."}
    r = D.check_diagnosis_sentences(s, [39, 41, 44], "teratoma of the right ovary, GCT of the left ovary, and "
                                    "open-cervix pyometra", "ovary")
    assert r["kept"] == [41, 44] and r["mask"] == [30, 41, 44]              # head noun needed: S31 stays visible
    s = {23: "The lesion was 0.5 cm from the fascia.", 26: "Cytokeratin, EMA and S100 were negative; vimentin positive.",
         30: "The findings established undifferentiated pleomorphic sarcoma with osteoclast-like giant cells.",
         12: "Numerous osteoclast-like giant cells were seen.", 2: "A breast lump was found."}
    r = D.check_diagnosis_sentences(s, [23, 26, 30], "undifferentiated pleomorphic sarcoma with osteoclast-like "
                                    "giant cells of the breast", "breast")
    assert r["kept"] == [30] and r["mask"] == [30]
    assert D.check_diagnosis_sentences(s, [23], None, None)["mask"] == []
    assert D.tokens("Haemangiomas and tumours") == D.tokens("hemangioma and tumor")


@pytest.mark.parametrize("dx,site,sentence,named", [
    ("thrombotic thrombocytopenic purpura", None, "Marrow biopsy was consistent with the diagnosis of TTP.", True),
    ("Peripheral Calcifying Odontogenic Cyst", "gingiva", "A diagnosis of PCOC was confirmed microscopically.", True),
    ("anal squamous cell carcinoma", "anus", "Liver biopsy revealed metastatic SCC with necrosis.", True),
    ("papillary thyroid carcinoma", "thyroid", "FNAC was consistent with PTC (Tir 5).", True),
    ("Kaposiform haemangioendothelioma (KHE)", None, "KHE was diagnosed.", True),
    ("undifferentiated pleomorphic sarcoma (UPS)", None, "Undifferentiated pleomorphic sarcoma was diagnosed.", True),
    ("Penicillium marneffei infection", None, "These features are characteristic of P. marneffei.", True),
    ("Nocardia farcinica infection", None, "Nocardia farcinica was isolated from the abscess.", True),
    ("histoplasmosis", None, "GMS stain showed Histoplasma capsulatum yeasts.", True),
    ("diffuse large B-cell lymphoma", None, "Biopsy confirmed DLBCL.", True),
    ("giant cell tumor of bone", "femur", "A giant cell tumour was diagnosed.", True),
    # evidence, or an unrelated abbreviation: stays visible
    ("intraductal papillary tumor with mucinous ductal ectasia", "pancreas",
     "The ductal epithelium was replaced by papillary proliferation of mucinous cells.", False),
    ("Langerhans cell histiocytosis", "bone", "Langerhans cells and histiocytes were CD1a positive.", False),
    ("giant cell tumor of bone", "femur", "Numerous giant cells were seen.", False),
    ("mesothelioma", "pleura", "Mesothelial cells were calretinin positive.", False),
    ("cystic teratoma", "ovary", "CT showed a mass.", False),
    ("multiple myeloma", None, "The lesion was 5 mm in size.", False),          # MM only in capitals
    # full-run examples (v10)
    ("angiomyolipoma", "kidney", "The histopathologic diagnosis of angiomyoiipoma was made.", True),   # typo
    ("cholangiocarcinoma", "liver", "The patient was diagnosed with stage IV ICC (T1N1M1).", True),
    ("hemophagocytic lymphohistiocytosis", None, "A diagnosis of HLH secondary to dengue was made.", True),
    ("multiple myeloma", None, "She was diagnosed with IgG kappa MM in May 2002.", True),
    ("coexistence of COF with a DC in the maxilla", "maxilla", "A diagnosis of COF was made.", True),
    ("type 1 autoimmune pancreatitis", "pancreas", "She was finally diagnosed with type 1 AIP.", True),
    ("Henoch-Sch\u00f6nlein purpura", None, "Henoch-Schonlein purpura was diagnosed.", True),
    ("Alport syndrome and Wilson's disease", None, "Wilson's disease was diagnosed in childhood.", True),
    ("angiosarcoma (AS)", None, "AS was diagnosed on biopsy.", True),
    ("hepatocellular carcinoma", "liver", "CT suggested HCC.", True),
    ("poorly differentiated thyroid carcinoma", "thyroid gland",
     "Features of papillary thyroid carcinoma and medullary thyroid carcinoma were absent.", False),
    ("poorly differentiated thyroid carcinoma", "thyroid gland", "FNA suggested poorly differentiated thyroid carcinoma.",
     True),
    ("enterocolitis including the ileal conduit", "ileum", "We confirmed mucosal healing of the ileal conduit.", False),
    ("metastatic adenocarcinoma", "breast", "The tumour was an adenocarcinoma.", True),    # "metastatic" is a stage word
    ("metastatic lung adenocarcinoma", None, "The tumour was an adenocarcinoma.", False),     # the organ is missing
])
def test_names_diagnosis(dx, site, sentence, named):
    from pathographrag import diagnosis as D
    assert D.names_diagnosis(sentence, D.diagnosis_profile(dx, site, "")) is named


def test_abbreviation_aliases():
    from pathographrag import diagnosis as D
    text = "Merkel cell carcinoma (MCC) of the cheek. Aspiration showed papillary thyroid carcinoma."
    assert "mcc" not in D.diagnosis_profile("papillary thyroid carcinoma", "thyroid", text)["aliases"]
    assert "src" in D.diagnosis_profile("signet-ring cell gastric adenocarcinoma", "stomach",
                                        "It was a signet-ring cell (SRC) adenocarcinoma.")["aliases"]
    prof = D.diagnosis_profile("pyoderma gangrenosum", "leg", "Pyoderma gangrenosum (PG) was suspected.")
    assert D.names_diagnosis("The clinical aspect was suggestive of PG.", prof)
    assert "vl" not in D.diagnosis_profile("visceral leishmaniasis", None, "")["aliases"]   # 2 letters: only if defined
    assert "pg" in D.diagnosis_profile("pyoderma gangrenosum", "leg", "")["aliases"]       # ... or in the lexicon
    assert ("HLH", "hemophagocytic lymphohistiocytosis") in D.abbreviations("HLH (hemophagocytic lymphohistiocytosis).")
    assert "icc" in D.diagnosis_profile("cholangiocarcinoma", "liver", "Intrahepatic cholangiocarcinoma (ICC).")["aliases"]
    assert "cga" not in D.diagnosis_profile("signet ring cell gastric adenocarcinoma", "stomach", "")["aliases"]
    assert D.same_word("leishmania", "leishmaniasis") and D.same_word("neurofibroma", "neurofibromatosis")
    assert not D.same_word("carcinoma", "carcinoid") and not D.same_word("histiocyte", "histiocytosis")


def test_stain_and_technique_names():
    assert EX.canonical_stains(["haematoxylin-eosin", "HE", "immunohistochemical staining", "IHC", "IF", "X200",
                                "Gomori-Grocott's", "FISH"]) == ["H&E", "IHC", "IF", "GMS", "FISH"]
    assert canonical_marker("gram-positive cocci in chains") == "Gram"
    assert marker_type("KRAS", "KRAS", "KRAS mutation by sequencing") == "molecular"
    assert marker_type("EGFR", "EGFR", "EGFR was positive") == "ihc"
    assert implausible_marker("insulinoma", "insulinoma") == "looks_like_diagnosis_or_structure"
    from pathographrag.markers import serology_test
    assert serology_test("vanillylmandelic acid") and serology_test("lupus anticoagulant")
    assert serology_test("IgG anticardiolipin", "aCL positive")
    assert not serology_test("Ber-EP4 antigen") and not serology_test("CD34 antibody")


def test_veterinary_flag():
    from pathographrag.diagnosis import veterinary
    assert veterinary("A 2-year-old spayed female Labrador dog was presented.")
    assert veterinary("A 9-year-old neutered male cat.")
    assert veterinary("A 10-year-old female Golden Retriever was presented to the Veterinary Teaching Hospital.")
    assert not veterinary("The CAT scan showed a cyst near the canine tooth.")
    assert not veterinary("A 45-year-old woman with a bovine pericardial patch.")
    # human patients with animal exposure (full-run false positives)
    assert not veterinary("A 6-year-old boy had scalp lesions. His kitten and the family dog were examined.")
    assert not veterinary("A 34-year-old veterinarian presented with fever after contact with cattle and sheep.")
    text = "He had flea bites from his cats and dogs. The owners of the pets were well."
    assert not veterinary(text, intro="A 52-year-old man presented with fever.")


def test_full_run_marker_names():
    for raw, canon in [("alpha-synuclein", "alpha-synuclein"), ("anaplastic lymphoma kinase (ALK)", "ALK"),
                       ("hepatitis B surface antigen", "HBsAg"), ("human epidermal growth factor receptor 2 (HER2)", "HER2"),
                       ("gross cystic disease fluid protein 15", "GCDFP-15"), ("glial fibrillary acidic", "GFAP"),
                       ("PD1", "PD-1"), ("PCK", "pan-CK"), ("CK AE1/AE3", "pan-CK"), ("estrogen receptors", "ER"),
                       ("beta-HCG", "hCG"), ("Foxp3", "FOXP3"), ("CD79alpha", "CD79a"),
                       ("t(11;22)(q24;q12)", "t(11;22)(q24;q12)")]:
        c = canonical_marker(raw)
        assert c == canon, raw
        assert implausible_marker(raw, c, marker_type(raw, c)) is None, raw
    assert marker_type("t(11;22)(q24;q12)", "t(11;22)(q24;q12)") == "molecular"
    assert implausible_marker("L858R mutation in EGFR exon 21", "L858R mutation in EGFR exon 21", "molecular") is None
    assert implausible_marker("Mycobacterium tuberculosis", "Mycobacterium tuberculosis")
    assert implausible_marker("malignant cells", "malignant cells")


def test_error_summary_groups_similar_errors():
    errs = pd.Series(["LLMError: HTTP 400: 21000 tokens", "LLMError: HTTP 400: 22500 tokens", None, "Timeout"])
    out = EX.error_summary(errs)
    assert out[0].startswith("2 × LLMError: HTTP N: N tokens") and len(out) == 2
    assert EX.error_summary(pd.Series([None, None])) == []


def test_parse_json_and_check_required():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure: {"a": [1, 2]} done') == {"a": [1, 2]}
    assert parse_json(r'{"text": "C:\data"}') == {"text": r"C:\data"}
    assert parse_json('{"a": [1, 2],') == {"a": [1, 2]}
    schema = {
        "type": "object",
        "properties": {
            "final_diagnosis": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "items": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["final_diagnosis", "items"],
    }
    repaired = repair_required({"items": []}, schema)
    assert repaired == {"items": [], "final_diagnosis": None}
    check_required(repaired, schema)
    check_required({"markers": [{"marker": "x", "result": "positive", "extent": None, "percent": None, "quote": "q"}],
                    "stains": [], "findings": [], "diagnosis": None, "site": None, "magnification": None,
                    "describes_other_modality": False}, EX.CAPTION_SCHEMA)
    with pytest.raises(ValueError):
        check_required({"markers": [{"marker": "x"}]}, EX.CAPTION_SCHEMA)
    strict_schema = {
        "type": "object",
        "properties": {"polarity": {"type": "string", "enum": ["present", "absent", "uncertain"]}},
        "required": ["polarity"],
        "additionalProperties": False,
    }
    check_required({"polarity": "absent"}, strict_schema)
    with pytest.raises(ValueError, match="one of"):
        check_required({"polarity": "likely"}, strict_schema)
    with pytest.raises(ValueError, match="unexpected properties"):
        check_required({"polarity": "present", "unsupported": True}, strict_schema)


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("server", ["response_format", "structured_outputs", "guided_json", "plain"], indirect=True)
def test_detect_mode_falls_back(server):
    client = LLMClient(server.url, "fake")
    assert client.detect_mode() == server.accepts
    out = client.chat_json(EX.CAPTION_SYSTEM, "Caption:\nTumour cells were positive for CD34.", EX.CAPTION_SCHEMA)
    assert out["markers"][0]["marker"] == "CD34"
    assert client.server_version() == "0.0-fake"


def test_run_batch_caches_resumes_and_records_errors(server, tmp_path):
    client = LLMClient(server.url, "fake", max_retries=0)
    items = [("a", "Caption:\npositive for CD34."), ("b", "Caption:\nnegative for S100."), ("c", "Caption:\nFAILME")]
    cache = tmp_path / "c.jsonl"
    res = run_batch(client, items, EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache, concurrency=3)
    assert res["a"]["output"]["markers"][0]["result"] == "positive" and res["c"]["error"]
    n = len(server.requests)
    res2 = run_batch(client, items, EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache, concurrency=3)
    assert len(server.requests) == n + 1          # only the failed item is retried
    assert res2["b"]["output"] == res["b"]["output"]
    run_batch(client, items[:1], EX.CAPTION_SYSTEM + " changed", EX.CAPTION_SCHEMA, cache, concurrency=1)
    assert len(server.requests) == n + 2          # new prompt version re-runs the item


def test_run_batch_invalidates_cache_when_item_input_changes(server, tmp_path):
    client = LLMClient(server.url, "fake", max_retries=0)
    cache = tmp_path / "c.jsonl"
    run_batch(client, [("same-case", "Caption: positive for CD34.")],
              EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache, concurrency=1)
    n = len(server.requests)

    run_batch(client, [("same-case", "Caption: negative for S100.")],
              EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache, concurrency=1)

    assert len(server.requests) == n + 1
    assert server.requests[-1]["messages"][-1]["content"] == "Caption: negative for S100."
    records = [json.loads(line) for line in cache.read_text().splitlines()]
    assert records[-1]["input_hash"] != records[0]["input_hash"]


def test_run_batch_reruns_answers_made_with_another_mode(tmp_path):
    """Answers cached by an older version (no mode stored) or made in plain mode are replaced."""
    s = FakeVLLM("response_format")
    try:
        cache = tmp_path / "c.jsonl"
        items = [("a", "Caption:\npositive for CD34."), ("b", "Caption:\nnegative for S100.")]
        plain = LLMClient(s.url, "fake", max_retries=0, mode="plain")
        res = run_batch(plain, items, EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache, concurrency=2)
        assert {r["mode"] for r in res.values()} == {"plain"}
        lines = [json.loads(x) for x in cache.read_text().splitlines()]
        lines[0].pop("mode")                                   # as written by v5
        cache.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        n = len(s.requests)
        client = LLMClient(s.url, "fake", max_retries=0)
        res = run_batch(client, items, EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache, concurrency=2)
        assert {r["mode"] for r in res.values()} == {"response_format"}
        assert len(s.requests) - n == 2 + 2                     # probes, then both items again
        n = len(s.requests)
        run_batch(LLMClient(s.url, "fake", max_retries=0), items, EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache)
        assert len(s.requests) == n                             # consistent cache: nothing sent
    finally:
        s.close()


def test_mode_falls_back_when_task_schema_is_rejected():
    s = FakeVLLM(accepts="guided_json", small_schemas_only="response_format")
    try:
        client = LLMClient(s.url, "fake", max_retries=0)
        assert client.detect_mode() == "response_format"             # tiny probe passes
        assert client.detect_mode(EX.CAPTION_SCHEMA) == "guided_json"  # real schema needs another mode
        out = client.chat_json(EX.CAPTION_SYSTEM, "Caption:\npositive for CD34.", EX.CAPTION_SCHEMA)
        assert out["markers"][0]["marker"] == "CD34"
    finally:
        s.close()


def test_no_mode_raises(tmp_path):
    s = FakeVLLM("nothing")
    try:
        with pytest.raises(LLMError, match="No structured-output mode"):
            LLMClient(s.url, "fake", max_retries=0).detect_mode()
    finally:
        s.close()


def test_task_probe_uses_the_real_prompt_and_enough_tokens():
    """The pilot fell back to plain JSON because a toy probe under the case schema ran out of tokens."""
    s = FakeVLLM("response_format", min_tokens=1000)
    try:
        client = LLMClient(s.url, "fake", max_retries=0)
        user = "Case text:\n[S1] Cells were positive for CD34.\n[S2] The final diagnosis was solitary fibrous tumour."
        assert client.detect_mode(EX.CASE_SCHEMA, EX.CASE_SYSTEM, user, 3000) == "response_format"
        assert s.requests[-1]["messages"][-1]["content"] == user and s.requests[-1]["max_tokens"] == 3000
        assert client.skipped_modes(EX.CASE_SCHEMA) == []
        # a long item whose answer is cut off says nothing about the mode: the mode is kept, not skipped
        client2 = LLMClient(s.url, "fake", max_retries=0)
        assert client2.detect_mode(EX.CASE_SCHEMA, EX.CASE_SYSTEM, user, 500) == "response_format"
        assert client2.skipped_modes(EX.CASE_SCHEMA) == []
        # ... and chat_json then gets the item through with more tokens
        out = client2.chat_json(EX.CASE_SYSTEM, user, EX.CASE_SCHEMA, max_tokens=500)
        assert out["final_diagnosis"] == "solitary fibrous tumour"
    finally:
        s.close()


def test_resume_keeps_the_cached_mode_without_probing(tmp_path):
    """The full run stopped when the first remaining case was cut off in every mode during the probe."""
    s = FakeVLLM("response_format")
    try:
        cache = tmp_path / "c.jsonl"
        items = [(f"k{i}", f"Caption:\npositive for CD{i}.") for i in range(4)]
        run_batch(LLMClient(s.url, "fake", max_retries=0), items[:2], EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache)
        n = len(s.requests)
        res = run_batch(LLMClient(s.url, "fake", max_retries=0), items, EX.CAPTION_SYSTEM, EX.CAPTION_SCHEMA, cache)
        assert len(s.requests) - n == 2                        # the two new items only: no probe requests
        assert {r["mode"] for r in res.values()} == {"response_format"}
    finally:
        s.close()


def test_skipped_modes_are_reported():
    s = FakeVLLM(accepts="guided_json", small_schemas_only="response_format")
    try:
        client = LLMClient(s.url, "fake", max_retries=0)
        client.detect_mode(EX.CASE_SCHEMA, EX.CASE_SYSTEM, "Case text:\n[S1] A mass.", 800)
        notes = client.skipped_modes(EX.CASE_SCHEMA)
        assert [n.split(":")[0] for n in notes] == ["response_format", "structured_outputs"]
        assert "anyOf" in notes[0] and client.known_mode(EX.CASE_SCHEMA) == "guided_json"
    finally:
        s.close()


def test_cut_off_answer_is_retried_with_more_tokens():
    s = FakeVLLM("response_format", min_tokens=1000)
    try:
        client = LLMClient(s.url, "fake", max_retries=0, mode="response_format")
        out = client.chat_json(EX.CAPTION_SYSTEM, "Caption:\npositive for CD34.", EX.CAPTION_SCHEMA, max_tokens=600)
        assert out["markers"][0]["marker"] == "CD34"
        assert [r["max_tokens"] for r in s.requests] == [600, 1200]
    finally:
        s.close()


def test_max_tokens_fit_the_context_window():
    s = FakeVLLM("response_format", max_model_len=4000)
    try:
        client = LLMClient(s.url, "fake", max_retries=0, mode="response_format")
        assert client.context_length() == 4000
        user = "Case text:\n[S1] " + "word " * 900 + "positive for CD34."           # ~7,000 characters with the prompt
        out = client.chat_json(EX.CASE_SYSTEM, user, EX.CASE_SCHEMA, max_tokens=3000)
        assert out["markers"][0]["marker"] == "CD34"
        sent = s.requests[-1]
        n_chars = sum(len(m["content"]) for m in sent["messages"])
        assert sent["max_tokens"] == 4000 - n_chars // 3 - 64 < 3000
    finally:
        s.close()


def test_context_overflow_uses_the_server_count():
    assert context_overflow("This model's maximum context length is 20480 tokens. However, you requested "
                            "22000 tokens (19000 in the messages, 3000 in the completion).") == (20480, 19000)
    assert context_overflow("maximum context length is 20480 tokens and your request has 18000 input tokens") \
        == (20480, 18000)
    assert context_overflow("HTTP 400: bad request") is None
    s = FakeVLLM("response_format", max_model_len=4000)
    try:
        client = LLMClient(s.url, "fake", max_retries=0, mode="response_format")
        client._max_len = 100000                  # pretend the server reported a larger window than it enforces
        out = client.chat_json(EX.CAPTION_SYSTEM, "Caption:\npositive for CD34.", EX.CAPTION_SCHEMA, max_tokens=5000)
        assert out["markers"][0]["marker"] == "CD34"
        assert s.requests[0]["max_tokens"] == 5000 and s.requests[1]["max_tokens"] < 4000
    finally:
        s.close()


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------
def test_caption_and_case_tables():
    images = pd.DataFrame({"file": ["f1", "f2", "f3"], "case_id": ["C1", "C1", "C2"],
                           "caption": ["Tumour cells positive for CD34, negative for S-100, desmin weakly positive "
                                       "(PAS, x400).", "Same caption", ""]})
    items, key_by_file = EX.caption_items(images)
    assert len(items) == 2                        # empty caption skipped
    blank = {"extent": None, "percent": None}
    res = {key_by_file["f1"]: {"output": {"markers": [
        {"marker": "CD34", "result": "positive", **blank, "quote": "positive for CD34"},
        {"marker": "S-100", "result": "negative", **blank, "quote": "negative for S100"},
        {"marker": "desmin", "result": "equivocal", **blank, "quote": "desmin weakly positive"},
        {"marker": "CD34", "result": "positive", **blank, "quote": "positive for CD34"},
        {"marker": "EMA", "result": "negative", **blank, "quote": "EMA was negative"},
        {"marker": "PAS", "result": "not_stated", **blank, "quote": "PAS"},
        {"marker": "not_stated", "result": "not_stated", **blank, "quote": "PAS"},
        {"marker": "spindle cell sarcoma", "result": "positive", **blank, "quote": "Tumour cells"}],
        "stains": ["PAS", "null"], "findings": [], "diagnosis": "null", "site": None, "magnification": "x400",
        "describes_other_modality": False}, "error": None}}
    meta, markers, dropped = EX.caption_tables(images, key_by_file, res)
    f1 = markers[markers["file"] == "f1"]
    assert list(f1["marker"]) == ["CD34", "S100", "desmin"]
    assert list(f1["quote_match"]) == ["exact", "exact", "exact"]          # S-100 vs S100 is the same text
    assert list(f1["marker_type"]) == ["ihc"] * 3
    assert set(markers.columns) >= set(EX.MARKER_COLUMNS)
    reasons = dict(zip(dropped.loc[dropped["file"] == "f1", "marker_raw"], dropped.loc[dropped["file"] == "f1", "reason"]))
    assert reasons == {"CD34": "duplicate", "EMA": "quote_not_in_text", "PAS": "stain_named_without_result",
                       "not_stated": "empty_name", "spindle cell sarcoma": "looks_like_diagnosis_or_structure"}
    m1 = meta.set_index("file").loc["f1"]
    assert m1["n_markers"] == 3 and list(m1["stains"]) == ["PAS"] and m1["diagnosis"] is None
    assert meta.set_index("file").loc["f3", "error"] == "empty caption"

    sentences = pd.DataFrame({"case_id": ["C1"] * 6, "sent_id": [1, 2, 3, 4, 5, 6],
                              "text": ["A pleural mass was found.", "Cells were positive for CD34 and PAS-positive.",
                                       "The final diagnosis was solitary fibrous tumour (SFT).",
                                       "Serum anti-Ro-52 antibodies were 40 U/ml.", "Margins were clear.",
                                       "SFT recurred after two years."]})
    items, trunc = EX.case_items(sentences, ["C1"])
    assert items[0][1].startswith("Case text:\n[S1] A pleural mass was found.") and not trunc
    res = {"C1": {"output": {"final_diagnosis": "solitary fibrous tumour", "diagnosis_stated": True,
                             "diagnosis_sentences": [3, 2, 5, 7],
                             "diagnosis_basis": "Histopathology and immunohistochemistry",
                             "differential_diagnoses": ["schwannoma", "null"], "primary_site": "pleura",
                             "markers": [{"marker": "CD34", "result": "positive", **blank, "sentence": 9,
                                          "quote": "positive for CD34"},
                                         {"marker": "PAS stain", "result": "positive", **blank, "sentence": 2,
                                          "quote": "PAS-positive"},
                                         {"marker": "anti-Ro-52", "result": "positive", **blank, "sentence": 4,
                                          "quote": "anti-Ro-52 antibodies were 40 U/ml"},
                                         {"marker": "CK7", "result": "negative", **blank, "sentence": 2,
                                          "quote": "CK7(-)"}],
                             "findings": [{"text": "spindle cells", "sentence": 2}]}, "error": None}}
    cases, cmarkers, findings, cdropped = EX.case_tables(sentences, ["C1"], res, set(), {"C1": "graph"})
    row = cases.iloc[0]
    assert list(row["diagnosis_sentences_model"]) == [2, 3, 5]             # out-of-range sentence dropped
    assert list(row["diagnosis_sentences"]) == [3]                         # 2 and 5 are evidence, left visible
    assert list(row["diagnosis_sentences_removed"]) == [2, 5]
    assert list(row["diagnosis_mentions"]) == [3, 6] and list(row["mask_sentences"]) == [3, 6]   # SFT alias
    assert list(row["diagnosis_aliases"]) == ["sft"]
    assert row["diagnosis_stated"] and row["diagnosis_in_text"] and row["benchmark_eligible"] and not row["veterinary"]
    assert row["diagnosis_basis"] == "histopathology"
    assert row["diagnosis_basis_raw"] == "Histopathology and immunohistochemistry"
    assert list(row["differential_diagnoses"]) == ["schwannoma"]
    cd34 = cmarkers.set_index("marker").loc["CD34"]
    assert pd.isna(cd34["sent_id"]) and cd34["quote_match"] == "exact"          # found in the full text
    pas = cmarkers.set_index("marker").loc["PAS"]
    assert pas["marker_type"] == "histochemical" and pas["sent_id"] == 2 and pas["quote_found"]
    assert dict(zip(cdropped["marker_raw"], cdropped["reason"])) == {"anti-Ro-52": "lab_test",
                                                                      "CK7": "quote_not_in_text"}
    assert findings.iloc[0]["sent_id"] == 2


def test_case_items_truncates_long_cases():
    sentences = pd.DataFrame({"case_id": ["C1"] * 3, "sent_id": [1, 2, 3], "text": ["x" * 30000] * 3})
    items, trunc = EX.case_items(sentences, ["C1"])
    assert trunc == {"C1"} and items[0][1].count("[S") == 1


# ---------------------------------------------------------------------------
# Scripts end to end on the fixture release
# ---------------------------------------------------------------------------
def test_steps_4_and_5_end_to_end(tmp_path, server):
    from fixture import build_fixture
    from pathographrag import ingest
    from test_ingest import fake_scores
    release = build_fixture(tmp_path / "mc")
    # give one kept case a diagnosis and marker sentence
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(release / "cases.parquet").to_pylist()
    for row in t:
        for c in row["cases"]:
            if c["case_id"] == "PMC100001_01":
                c["case_text"] += " Tumour cells were positive for CD34 and negative for STAT6. The final diagnosis was solitary fibrous tumour."
    pq.write_table(pa.table({"article_id": [r["article_id"] for r in t], "cases": pa.array([r["cases"] for r in t])}),
                   release / "cases.parquet")
    sel = tmp_path / "sel"
    ingest.write_outputs(ingest.select_pathology(release, image_scores=fake_scores()), sel)
    split = tmp_path / "split"
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True)  # noqa: E731
    p = run(ROOT / "scripts/02_split.py", "--selection-dir", sel, "--multicare-dir", release, "--out-dir", split,
            "--test-from-year", "2021")
    assert p.returncode == 0, p.stderr
    text = tmp_path / "text"
    p = run(ROOT / "scripts/04_prepare_text.py", "--selection-dir", sel, "--split-dir", split, "--out-dir", text)
    assert p.returncode == 0, p.stderr
    assert (text / "sentences.parquet").exists() and "Sentences" in (text / "text_report.md").read_text()
    ext = tmp_path / "ext"
    p = run(ROOT / "scripts/05_extract.py", "--selection-dir", sel, "--text-dir", text, "--split-dir", split,
            "--out-dir", ext, "--base-url", server.url, "--model", "fake", "--concurrency", "4")
    assert p.returncode == 0, p.stderr
    cases = pd.read_parquet(ext / "case_extraction.parquet").set_index("case_id")
    assert cases.loc["PMC100001_01", "final_diagnosis"] == "solitary fibrous tumour"
    assert cases.loc["PMC100001_01", "diagnosis_stated"]
    cm = pd.read_parquet(ext / "case_markers.parquet")
    assert {("CD34", "positive"), ("STAT6", "negative")} <= set(zip(cm["marker"], cm["result"]))
    assert (cm["quote_match"] == "exact").all()
    for f in ("caption_dropped_markers.parquet", "case_dropped_markers.parquet"):
        assert "reason" in pd.read_parquet(ext / f).columns
    report = (ext / "extract_report.md").read_text()
    assert "## Captions" in report and "Benchmark eligibility" in report and "Quote found in the case text" in report
    assert "cases via response_format" in report and "histopathology 1" in report
    assert "| Eligible |" in report and "Diagnosis sentences tagged by the model" in report
    assert cases.loc["PMC100001_01", "benchmark_eligible"]
    assert len(cases.loc["PMC100001_01", "mask_sentences"]) == 1
    cache = [json.loads(x) for x in (ext / "cache" / "cases.jsonl").read_text().splitlines()]
    assert {r["mode"] for r in cache} == {"response_format"}
    n_req = len(server.requests)
    p = run(ROOT / "scripts/05_extract.py", "--selection-dir", sel, "--text-dir", text, "--split-dir", split,
            "--out-dir", ext, "--base-url", server.url, "--model", "fake")
    assert p.returncode == 0 and len(server.requests) == n_req          # everything cached: no requests at all
    assert "cases via response_format" in (ext / "extract_report.md").read_text()

    # inspection report
    p = run(ROOT / "tools/inspect_extraction.py", "--extract-dir", ext, "--text-dir", text, "--selection-dir", sel)
    assert p.returncode == 0, p.stderr
    md = (ext / "inspect.md").read_text()
    for h in ("## 1. Errors", "## 2. Marker quotes", "## 3b. Diagnosis sentences", "## 4. Diagnosis basis",
              "## 6. Samples"):
        assert h in md

    # marker review: sample, "correct" one row, score
    review = tmp_path / "review.csv"
    p = run(ROOT / "tools/marker_review.py", "sample", "--extract-dir", ext, "--selection-dir", sel, "--out", review,
            "--n-marker", "5", "--n-other", "5")
    assert p.returncode == 0, p.stderr
    sheet = pd.read_csv(review, dtype=str, keep_default_na=False)
    assert {"caption", "extracted", "corrected", "notes"} <= set(sheet.columns)
    sheet.loc[0, "corrected"] = (sheet.loc[0, "corrected"] + "; EMA -").strip("; ")
    sheet.to_csv(review, index=False)
    p = run(ROOT / "tools/marker_review.py", "score", "--review", review)
    assert p.returncode == 0, p.stderr
    assert "Marker + polarity" in p.stdout and "ema" in p.stdout.lower()


def test_marker_review_parsing():
    sys.path.insert(0, str(ROOT / "tools"))
    import marker_review as MR
    assert MR.parse_markers("CD34 +; cytokeratin 7 -; Ki-67 + 30%; EMA ?; CD99 .") == {
        ("cd34", "+"), ("ck7", "-"), ("ki-67", "+"), ("ema", "?"), ("cd99", ".")}
    assert MR.parse_markers("") == set()
    assert MR.parse_markers("S-100 -") == MR.parse_markers("S100 -")


def test_v11_marker_names():
    for raw, canon in [("DES", "desmin"), ("cytoplasmic kappa", "kappa"), ("CK", "pan-CK"),
                       ("placental alkaline phosphatase", "PLAP"),
                       ("Ziehl Neelsen (ZN) stain for acid fast bacilli (AFB)", "AFB stain")]:
        assert canonical_marker(raw) == canon, raw
    assert implausible_marker("CD", "CD") == "empty_name"
    assert implausible_marker("direct immunofluorescence", "direct immunofluorescence") == "generic_name"
