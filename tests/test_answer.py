import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pathographrag import answer as A  # noqa: E402


def record():
    return {"case_id": "T1", "age": 52, "gender": "Female", "query": {
        "sentences": [{"sent_id": 1, "text": "A gastric mass of 4 cm."},
                      {"sent_id": 3, "text": "Tumour cells were positive for CD117 and DOG1."},
                      {"sent_id": 4, "text": "The final diagnosis was [diagnosis withheld]."}],
        "images": [{"caption": "[caption withheld]"}, {"caption": "Spindle cells (H&E)."}, {"caption": "Spindle cells (H&E)."},
                   {"caption": "CD117 staining."}]}}


def test_question_sources_and_prompt():
    src, cut = A.question_sources(record())
    assert list(src) == ["S1", "S3", "S4", "C1", "C2"] and not cut                 # withheld and repeated captions go
    assert src["C1"] == "Spindle cells (H&E)."
    src2, cut2 = A.question_sources(record(), max_chars=40)
    assert list(src2) == ["S1", "C1", "C2"] and cut2
    ev = {"E1": "Diagnosis: GIST | Markers: CD117+"}
    p = A.build_prompt(record(), src, ev, cut)
    assert p.startswith("Question case (patient: 52, Female):\n[S1] A gastric mass")
    assert "Figure captions:\n[C1] Spindle cells (H&E)." in p and "[E1] Diagnosis: GIST" in p
    none = A.build_prompt(record(), src, {}, cut)
    assert "No past cases are given" in none and "[E1]" not in none
    assert A.prompt_key("T1", "fused", p) != A.prompt_key("T1", "fused", none) == A.prompt_key("T1", "fused", none)
    assert "[the rest of the text is cut for length]" in A.build_prompt(record(), src2, {}, cut2)


def test_verify_citations():
    src, _ = A.question_sources(record())
    ev = {"E1": "Diagnosis: GIST | Markers: CD117+, DOG1+"}
    ans = {"diagnosis": "GIST", "evidence": [
        {"source": "S3", "quote": "positive for CD117 and DOG1", "point": "immunoprofile"},
        {"source": "[E1]", "quote": "CD117+, DOG1+", "point": "past case"},
        {"source": "S2", "quote": "anything", "point": "hidden sentence"},
        {"source": "C2", "quote": "smooth muscle actin", "point": "not there"}], "past_cases_used": ["E1", "E7"]}
    v = A.verify_citations(ans, src, ev)
    assert (v["n_citations"], v["n_supported"], v["n_missing_source"]) == (4, 2, 1) and not v["all_supported"]
    assert v["cites_question"] and v["past_cases_used"] == ["E1"] and v["past_cases_unknown"] == ["E7"]
    ok = A.verify_citations({"evidence": ans["evidence"][:2]}, src, ev)
    assert ok["all_supported"]
    assert not A.verify_citations({"evidence": []}, src, ev)["all_supported"]
    assert A.source_id("sentence S 12") == "S12" and A.source_id("e3") == "E3" and A.source_id("figure") is None


def test_clean_and_mcnemar():
    assert A.clean_diagnosis(" GIST of the [diagnosis withheld]. ") == "GIST of the"
    assert A.clean_diagnosis(None) == ""
    x, y, p = A.mcnemar([1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0])
    assert (x, y) == (5, 0) and p == pytest.approx(2 / 32)
    assert A.mcnemar([1, 0], [1, 0]) == (0, 0, 1.0)
    assert A.mcnemar([1, 0, 1, 0], [0, 1, 0, 1])[2] == pytest.approx(1.0)


def test_evidence_builder():
    graph = {"nodes": {
        "Case": pd.DataFrame({"case_id": ["G1"], "final_diagnosis": ["gastrointestinal stromal tumour"],
                              "primary_site": ["stomach"], "age": [60], "gender": ["Male"]}),
        "Finding": pd.DataFrame({"finding": ["spindle cell"], "text": ["spindle cells in fascicles"]}),
        "Chunk": pd.DataFrame({"case_id": ["G1", "G1"], "order": [0, 1],
                               "text": ["A 60-year-old man had abdominal pain.", "The spindle cells were CD117 positive."]})},
        "edges": {"HAS_FINDING": pd.DataFrame({"src": ["G1"], "dst": ["spindle cell"]})}}
    cm = pd.DataFrame({"case_id": ["G1"] * 3, "marker": ["desmin", "CD117", "DOG1"],
                       "result": ["negative", "positive", "tested"]})
    b = A.EvidenceBuilder(graph, cm)
    d = b.describe("G1", {"CD117": "positive"}, {"spindle", "cell", "cd117"})
    assert d.startswith("Diagnosis: gastrointestinal stromal tumour | Site: stomach | Patient: 60, Male")
    assert "Markers: CD117+, desmin-" in d and "DOG1" not in d                     # shared markers first; no result: left out
    assert "Findings: spindle cells in fascicles" in d and 'Excerpt: "The spindle cells were CD117 positive."' in d
    assert "as in this patient" not in d                                           # plain: no comparison
    d = b.describe("G1", {"CD117": "positive", "desmin": "positive", "S100": "negative"}, set(), compare=True)
    assert "Markers as in this patient: CD117+" in d and "Markers opposite to this patient: desmin- (this patient desmin+)" in d
    assert "as in this patient" not in b.describe("G1", {"S100": "negative"}, set(), compare=True)  # nothing shared


def test_diagnosis_summary_and_structured_prompt():
    keys = {"a": "D1", "b": "D2", "c": "D1", "d": "TXT:x"}
    text = {"a": "solitary fibrous tumour", "b": "hemangiopericytoma", "c": "SFT of the pleura", "d": "lipoma"}
    s = A.diagnosis_summary(["a", "b", "c", "d"], keys, text)
    assert s == "solitary fibrous tumour (E1, E3); hemangiopericytoma (E2); lipoma (E4)"
    src, cut = A.question_sources(record())
    p = A.build_prompt(record(), src, {"E1": "Diagnosis: x"}, cut, s, "structured")
    assert A.PAST_HEADER["structured"] in p and f"Their diagnoses: {s}\n[E1] Diagnosis: x" in p
    plain = A.build_prompt(record(), src, {"E1": "Diagnosis: x"}, cut, s, "plain")
    assert "Their diagnoses" not in plain and A.PAST_HEADER["plain"] in plain


def test_second_opinion_prompt():
    src, cut = A.question_sources(record())
    p = A.build_prompt(record(), src, {"E1": "Diagnosis: GIST"}, cut, None, "structured", ("leiomyoma", ["schwannoma"]))
    tail = p.split("[E1] Diagnosis: GIST", 1)[1]
    assert "Your first reading of this case, from the question alone:\nDiagnosis: leiomyoma; differential: schwannoma" in tail
    assert tail.rstrip().endswith(A.REVISE_NOTE)
    assert "first reading" not in A.build_prompt(record(), src, {}, cut, None, "structured", ("", []))
    assert A.base_condition("fused_revise") == "fused" and A.base_condition("none") == "none"


def test_case_prompts_are_unchanged_by_the_knowledge_baseline():
    """The step 13 conditions must not change a byte of the case conditions' prompts (their answers are cached
    by prompt): these hashes are of the prompts as they were before the knowledge baseline was added."""
    import hashlib
    import json
    src, cut = A.question_sources(record())
    src2, cut2 = A.question_sources(record(), max_chars=40)
    ev = {"E1": "Diagnosis: GIST | Markers: CD117+", "E2": "Diagnosis: leiomyoma"}
    now = {"none": A.build_prompt(record(), src, {}, cut),
           "plain": A.build_prompt(record(), src, ev, cut),
           "struct": A.build_prompt(record(), src, ev, cut, "GIST (E1); leiomyoma (E2)", "structured"),
           "revise": A.build_prompt(record(), src, ev, cut, "GIST (E1)", "structured", ("leiomyoma", ["schwannoma"])),
           "cut": A.build_prompt(record(), src2, {}, cut2),
           "system": A.ANSWER_SYSTEM, "schema": json.dumps(A.ANSWER_SCHEMA, sort_keys=True)}
    want = {"none": "73dfdf30f2", "plain": "803ec01d16", "struct": "442bef2183", "revise": "d0b7c896bc",
            "cut": "00cce885b1", "system": "89a29ba434", "schema": "ceed248bed"}
    assert {k: hashlib.sha1(v.encode()).hexdigest()[:10] for k, v in now.items()} == want


def test_knowledge_prompt():
    src, cut = A.question_sources(record())
    ev = {"E1": A.passage_line("Pathology_Robbins", "GIST  arises from   interstitial cells of Cajal.")}
    assert ev["E1"] == "Pathology Robbins: GIST arises from interstitial cells of Cajal."
    p = A.build_prompt(record(), src, ev, cut, "ignored (E1)", "structured", ("leiomyoma", []), knowledge=True)
    assert A.KNOW_HEADER in p and "Their diagnoses" not in p and "Similar past cases" not in p
    assert p.rstrip().endswith(A.KNOW_REVISE_NOTE) and A.REVISE_NOTE not in p
    assert A.KNOW_NONE in A.build_prompt(record(), src, {}, cut, knowledge=True)
    assert A.is_knowledge("know_revise") and not A.is_knowledge("fused") and A.base_condition("know_revise") == "know"
    assert A.system_for("know") == A.KNOW_SYSTEM and A.system_for("bm25_revise") == A.ANSWER_SYSTEM
    # the same task and output fields; only the evidence paragraph differs
    assert A.KNOW_SYSTEM.split("\n", 1)[0] == A.ANSWER_SYSTEM.split("\n", 1)[0]
    assert A.KNOW_SYSTEM.split("Give:")[1].split("- past_cases_used")[0] == A.ANSWER_SYSTEM.split("Give:")[1].split("- past_cases_used")[0]
    assert set(A.ALL_CONDITIONS) == set(A.CONDITIONS) | {"know", "know_revise"}
    assert len(A.passage_line("t", "word " * 400, 100)) <= 104
