import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pathographrag.benchmark import (  # noqa: E402
    MASK, leak_prompt, mask_sentence, mask_spans, mask_term, parse_leaks, pixel_duplicates, profile_for,
    screen_leak,
)

DATA = ROOT / "tests" / "data"


@pytest.mark.parametrize("dx,site,text,caption,expected", [
    ("solitary fibrous tumour", "pleura", "Solitary fibrous tumour (SFT) of the pleura.",
     "Solitary fibrous tumour of the pleura showing STAT6 nuclear staining (x200).",
     f"{MASK} of the pleura showing STAT6 nuclear staining (x200)."),
    ("solitary fibrous tumour", "pleura", "Solitary fibrous tumour (SFT) of the pleura.",
     "SFT, CD34 positive.", f"{MASK}, CD34 positive."),                              # the case's abbreviation
    ("solitary fibrous tumour", "pleura", "Solitary fibrous tumour (SFT) of the pleura.",
     "Spindle cells in a fibrous stroma, H&E x100.", None),                         # one word is evidence
    ("solitary fibrous tumour", "pleura", "", "Solitary fibrous tumours are rare.", f"{MASK} are rare."),
    ("gastrointestinal stromal tumor", "stomach", "A gastrointestinal stromal tumor (GIST) of the stomach.",
     "Gastrointestinal stromal tumour with spindle cells; CD117 positive.", f"{MASK} with spindle cells; CD117 positive."),
    ("gastrointestinal stromal tumor", "stomach", "", "Gastric mucosa with ulceration.", None),
    ("Langerhans cell histiocytosis", "bone", "Langerhans cell histiocytosis (LCH) of bone.",
     "Langerhans cell histiocytosis, CD1a positive.", f"{MASK}, CD1a positive."),
    ("Langerhans cell histiocytosis", "bone", "", "Langerhans cells and histiocytes (x400).", None),
    ("signet-ring cell adenocarcinoma", "stomach", "", "Signet-ring cell adenocarcinoma infiltrating the wall.",
     f"{MASK} infiltrating the wall."),
])
def test_mask_spans(dx, site, text, caption, expected):
    masked, n = mask_spans(caption, profile_for(dx, site, text))
    assert masked == (expected or caption) and n == (1 if expected else 0)


@pytest.mark.parametrize("dx,site,text,words,verdict", [
    ("solitary fibrous tumour", None, "SFT, CD34 positive.", "SFT", "accept"),               # an abbreviation
    ("nemaline myopathy", None, "NMs are rare.", "NMs", "accept"),                           # the case's own, plural
    ("gastric lipoma", "stomach", "He had removal of the lipoma.", "lipoma", "judge"),
    ("non-Hodgkin lymphoma", None, "A non Hodgkin’s lymphoma.", "non-Hodgkin's lymphoma", "judge"),  # spelling
    ("solitary fibrous tumour", None, "Older reports call it a haemangiopericytoma.", "haemangiopericytoma", "judge"),
    ("follicular lymphoma", None, "Expression of CD20 by neoplastic B lymphocytes.",
     "expression of CD20 by neoplastic B lymphocytes", "judge"),                              # the judge says finding
    ("renal medullary carcinoma", "kidney", "(A) SMARCB1-deficient tumour.", "SMARCB1-deficient", "marker_or_finding"),
    ("ALK-positive anaplastic large cell lymphoma", None, "Cells were ALK-positive.", "ALK-positive", "marker_or_finding"),
    ("squamous cell carcinoma", None, "A carcinoma was seen.", "carcinoma", "judge"),        # the judge: broader
    ("anaplastic hemangiopericytoma", None, "A hemangiopericytoma.", "hemangiopericytoma", "judge"),  # the judge: same
    ("gastric lipoma", "stomach", "He had removal of the mass.", "lipoma", "not_in_text"),
    ("gastric lipoma", "stomach", "The lesion was removed.", "the lesion", "generic"),
    ("renal medullary carcinoma", "kidney", f"A renal {MASK}.", f"renal {MASK}", "empty"),
    ("gastric lipoma", "stomach", "a b c d e f g h i j k l m n", "a b c d e f g h i j k l m n", "too_long"),
])
def test_screen_leak(dx, site, text, words, verdict):
    case = "Nemaline myopathy (NM) is a congenital myopathy." if dx == "nemaline myopathy" else ""
    assert screen_leak(words, text, profile_for(dx, site, case), dx) == verdict


def test_parse_leaks_and_mask_term():
    prof = profile_for("solitary fibrous tumour", None, "")
    out = {"leaks": [{"item": "S2", "words": "haemangiopericytoma"}, {"item": "[C1]", "words": "SFT."},
                     {"item": "S9", "words": "x"}, {"item": "sentence 2", "words": "x"},
                     {"item": "S2", "words": "CD34"}, {"item": "S2", "words": "fibrous neoplasm"},
                     {"item": "S2", "words": "angioma"}]}
    ok, ask, bad = parse_leaks(out, {2: "Called a haemangiopericytoma; CD34 positive.", 3: "A fibrous neoplasm."},
                               {1: "SFT, CD34+."}, {**prof, "aliases": {"sft"}}, "solitary fibrous tumour")
    assert ok == [("C1", "SFT")]
    assert ask == [("S2", "haemangiopericytoma"), ("S3", "fibrous neoplasm")]    # found in the next sentence
    assert [why for *_, why in bad] == ["no_such_item", "bad_item", "marker_or_finding", "not_in_text"]
    assert mask_term("Lipomas and a lipoma; lipomatosis.", "lipoma") == (f"{MASK} and a {MASK}; lipomatosis.", 2)
    assert mask_term("A non Hodgkin’s lymphoma.", "non-Hodgkin's lymphoma") == (f"A {MASK}.", 1)


def test_gold_check_and_flags():
    from pathographrag.benchmark import bare_abbreviation, check_gold, marker_named
    from pathographrag.diagnosis import veterinary
    s = {1: "A 50-year-old man had a back mass.", 2: "Elastofibroma dorsi (ED) is a rare tumour.", 3: "Histology confirmed ED."}
    full = " ".join(s.values())
    assert bare_abbreviation("ED") and bare_abbreviation("IgG4-RD") and not bare_abbreviation("EHV-1 infection")
    assert check_gold({"final_diagnosis": "elastofibroma dorsi", "sentence": 3, "same": True}, "ED", s, full) == \
        ("expanded", "elastofibroma dorsi")
    assert check_gold({"final_diagnosis": "ED", "sentence": 3, "same": True}, "ED", s, full) == ("same", "ED")
    s2 = {5: "Esophageal biopsy confirmed herpes simplex esophagitis (HSE)."}
    assert check_gold({"final_diagnosis": "herpes simplex esophagitis", "sentence": 5, "same": False},
                      "herpes simplex encephalitis", s2, s2[5]) == ("corrected", "herpes simplex esophagitis")
    assert check_gold({"final_diagnosis": "herpes zoster", "sentence": 5, "same": False},     # not in the text
                      "herpes simplex encephalitis", s2, s2[5]) == ("unverified", "herpes simplex encephalitis")
    assert marker_named("IgG4-related disease") and marker_named("AML with RUNX1::RUNX1T1 fusion")
    assert marker_named("anti-NMDAR encephalitis") and not marker_named("squamous cell carcinoma (SCC)")
    assert veterinary("Three one-month-old donkey foals from a farm died.")


def test_mask_forms_and_cell_tumours():
    from pathographrag.benchmark import mask_forms
    assert mask_forms("Rhizopus oryzae") == ["Rhizopus oryzae", "Rhizopus", "R. oryzae"]
    assert mask_forms("Gastric lipoma") == ["Gastric lipoma"]
    assert mask_term("No stone residue; the stones were removed.", "stones")[1] == 2
    p = profile_for("giant cell tumor of bone (GCTB)", "bone", "")
    assert mask_spans("Several multinucleated giant cells (H&E).", p)[1] == 0          # a finding, not the name
    assert mask_spans("A giant cell tumour of the femur.", p)[0] == f"A {MASK} of the femur."
    p = profile_for("solitary fibrous tumour", "pleura", "")
    assert mask_spans("Findings of solitary anaplastic fibrous tumor/hemangiopericytoma.", p)[0] == \
        f"Findings of {MASK}."                                       # the name after the slash goes with it


@pytest.mark.parametrize("dx,site,text,expected,what", [
    # second review round: names the in-place masking let through
    ("metastatic lung adenocarcinoma", "lung", "These findings support the diagnosis of pulmonary adenocarcinoma.",
     f"These findings support the diagnosis of {MASK}.", "masked"),                  # organ adjective, stage word
    ("metastatic lung adenocarcinoma", "lung", "Diagnosis of adenocarcinoma, likely of pulmonary origin; TTF-1+.",
     f"Diagnosis of {MASK}, likely of {MASK} origin; TTF-1+.", "masked"),               # word by word, not hidden
    ("S. stercoralis pneumonia", "lung", "Strongyloides stercoralis larvae were seen.", f"{MASK} larvae were seen.",
     "masked"),                                                                          # the organism in full
    ("BCs of the stomach", "stomach", "A benign bronchogenic cyst (BC).", f"A benign {MASK} ({MASK}).", "masked"),
    ("AL amyloidosis combined with pulmonary adenocarcinoma", "colon", "The lung showed pulmonary adenocarcinoma.",
     f"The lung showed {MASK}.", "masked"),                                              # the second disease too
    ("cervical squamous cell carcinoma (SCC)", "cervix", "Serum SCC antigen rose to 2.2 ng/mL.",
     "Serum SCC antigen rose to 2.2 ng/mL.", "unchanged"),                               # SCC the marker
    ("giant cell tumor of bone (GCTB)", "bone", "Multinucleated giant cells were seen.",
     "Multinucleated giant cells were seen.", "unchanged"),
])
def test_mask_sentence(dx, site, text, expected, what):
    case = "A bronchogenic cyst (BC) of the stomach." if dx.startswith("BCs") else ""
    assert mask_sentence(text, profile_for(dx, site, case)) == (expected, what)


@pytest.mark.parametrize("dx,site,text,expected", [
    # third review round
    ("pancreatic heterotopia", "duodenum", "Histopathology image of duodenal HP.",
     f"Histopathology image of duodenal {MASK}."),                       # "heterotopic pancreas (HP)" in the case
    ("peritoneal tuberculosis", "peritoneum", "A positive culture for MTBC.", f"A positive culture for {MASK}."),
    ("peritoneal tuberculosis", "peritoneum", "She received first-line antituberculosis drugs.",
     f"She received first-line {MASK} drugs."),
    ("hydatid cyst", "liver", "Echinococcus granulosus scolices; E. granulosus hooklets.", f"{MASK} scolices; {MASK} hooklets."),
    ("coexisting LS and morphea", "skin", "Biopsy revealed the features of morphea.",
     f"Biopsy revealed the features of {MASK}."),
    ("secondary syphilis", "skin", "A Treponema pallidum hemagglutination assay was positive.",
     f"A {MASK} hemagglutination assay was positive."),
])
def test_mask_round_3(dx, site, text, expected):
    case = "Heterotopic pancreas (HP) is rare." if dx.startswith("pancreatic") else ""
    assert mask_sentence(text, profile_for(dx, site, case))[0] == expected


@pytest.mark.parametrize("dx,site,text,expected", [
    # fifth review round
    ("Giant cell tumor of the bone", "femur", "Osteoclastic giant cells throughout the tumor.",
     "Osteoclastic giant cells throughout the tumor."),                    # a finding, even beside "tumor"
    ("Giant cell tumor of the bone", "femur", "A giant cell tumour of the femur.", f"A {MASK} of the femur."),
    ("acute tubular necrosis and acute interstitial nephritis", "kidney", "Moderate acute tubular epithelial injury.",
     "Moderate acute tubular epithelial injury."),                           # no head word: not the name
    ("acute myocardial ischemia secondary to RCA thrombosis", "heart", "Thrombi in the middle RCA.",
     "Thrombi in the middle RCA."),                                          # RCA names the cause, not the diagnosis
    ("DLBCL, a germinal center B-cell subtype", "stomach", "Diffuse large B-cell lymphoma, H&E.", f"Diffuse {MASK}, H&E."),
    ("KSHV-MCD", "lymph node", "The diagnosis was multicentric Castleman disease.", f"The diagnosis was {MASK}."),
])
def test_mask_round_5(dx, site, text, expected):
    assert mask_sentence(text, profile_for(dx, site, ""))[0] == expected


@pytest.mark.parametrize("dx,site,text,expected", [
    # sixth review round
    ("pancreatic neuroendocrine tumor", "pancreas", "A neuroendocrine neoplasm of pancreatic origin.",
     f"A {MASK} of pancreatic origin."),                                    # tumour ~ neoplasm
    ("poorly differentiated adenocarcinoma", "stomach", "Showed adenocarcinomatous differentiation.",
     f"Showed {MASK} differentiation."),                                    # the grade alone is not the name
    ("poorly differentiated thyroid carcinoma", "thyroid", "Papillary thyroid carcinoma was excluded.",
     "Papillary thyroid carcinoma was excluded."),                          # but here it is part of the name
    ("unresectable advanced sigmoid colon cancer", "sigmoid colon", "Adenocarcinoma of the sigmoid colon.",
     f"{MASK}."),                                                           # the histological type of the cancer
    ("disseminated toxoplasmosis", "brain", "NAATs were positive for T. gondii.", f"NAATs were positive for {MASK}."),
    ("TB meningitis with disseminated tuberculosis", "brain", "CSF consistent with TBM; ATT was started.",
     f"CSF consistent with {MASK}; {MASK} was started."),
    ("gastrointestinal stromal tumor (GIST)", "stomach", "Imaging suggested a malignant stromal tumor.",
     f"Imaging suggested a malignant {MASK}."),                             # the gut site left out
    ("diffuse large B-cell lymphoma", "stomach", "Diffuse large B-cell lymphoma with atypical large lymphocytes.",
     f"Diffuse {MASK} with atypical large lymphocytes."),                   # cell size is morphology
    ("peritoneal tuberculosis", "peritoneum", "Mycobacterium avium was not grown.", "Mycobacterium avium was not grown."),
])
def test_mask_round_6(dx, site, text, expected):
    assert mask_sentence(text, profile_for(dx, site, ""))[0] == expected


def test_round_7_bugs():
    # an abbreviation claim is masked in capitals only: "MM" is not the unit "mm"
    assert mask_term("A 72 x 48 mm mass; MM was excluded.", "MM") == (f"A 72 x 48 mm mass; {MASK} was excluded.", 1)
    # AL amyloidosis: the AA stain stays visible
    p = profile_for("AL-type cardiac amyloidosis", "heart", "")
    assert "aa" not in p["aliases"] and "al" in p["aliases"]
    assert mask_sentence("Staining was AA-negative and kappa-positive.", p)[0] == "Staining was AA-negative and kappa-positive."


def test_unsupported_expansion_and_nonspecific():
    from pathographrag.benchmark import nonspecific, unsupported_expansion
    assert unsupported_expansion("Leydig cell endocervical hyperplasia (LEGH)") == "LEGH"
    assert unsupported_expansion("gastrointestinal stromal tumor (GIST)") is None
    assert unsupported_expansion("angioimmunoblastic T cell lymphoma (AITL)") is None
    assert nonspecific("chronic inflammatory process") and not nonspecific("fibrosis")


def test_gold_check_keeps_detail_out():
    from pathographrag.benchmark import check_gold
    s = {3: "Final pathology: embryonal rhabdomyosarcoma, non-metastatic.", 4: "Resection: dedifferentiated adamantinoma.",
         5: "Final: poorly differentiated high-grade HCC.", 6: "DLBCL, not otherwise specified (GCB type)."}
    full = " ".join(s.values())
    assert check_gold({"final_diagnosis": "non-metastatic rhabdomyosarcoma", "sentence": 3, "same": False},
                      "embryonal rhabdomyosarcoma", s, full) == ("same", "embryonal rhabdomyosarcoma")   # less detail
    assert check_gold({"final_diagnosis": "poorly differentiated high-grade HCC", "sentence": 5, "same": False},
                      "HCC", s, full) == ("same", "HCC")                                                 # grade only
    s3 = {1: "Pathology: massive necrotic primary hepatic carcinosarcoma."}
    assert check_gold({"final_diagnosis": "massive necrotic primary hepatic carcinosarcoma", "sentence": 1,
                       "same": False}, "primary hepatic carcinosarcoma", s3, s3[1]) == \
        ("same", "primary hepatic carcinosarcoma")                                     # only detail added
    assert check_gold({"final_diagnosis": "DLBCL, not otherwise specified (GCB type)", "sentence": 6, "same": True},
                      "DLBCL", s, full) == ("same", "DLBCL")                                             # no expansion
    assert check_gold({"final_diagnosis": "dedifferentiated adamantinoma", "sentence": 4, "same": False},
                      "classic adamantinoma", s, full) == ("corrected", "dedifferentiated adamantinoma")  # a real change
    s4 = {1: "Kawasaki disease (KD) was suspected.", 2: "Final diagnosis: complete KD."}
    assert check_gold({"final_diagnosis": "complete KD", "sentence": 2, "same": False}, "Kawasaki disease", s4,
                      " ".join(s4.values())) == ("same", "Kawasaki disease")             # the abbreviation is no better
    s5 = {1: "Diffuse large B-cell lymphoma, not otherwise specified (GCB type per Hans algorithm)."}
    assert check_gold({"final_diagnosis": "Diffuse large B-cell lymphoma, not otherwise specified (GCB type per Hans)",
                       "sentence": 1, "same": True}, "DLBCL", s5, s5[1]) == ("expanded", "Diffuse large B-cell lymphoma")
    s6 = {1: "The resection showed a pathologic complete response.", 2: "Parathyroid apoplexy was confirmed."}
    assert check_gold({"final_diagnosis": "pathologic complete response", "sentence": 1, "same": False},
                      "adenocarcinoma", s6, s6[1]) == ("same", "adenocarcinoma")               # a treatment result
    assert check_gold({"final_diagnosis": "parathyroid apoplexy", "sentence": 2, "same": False},
                      "parathyroid adenoma", s6, s6[2]) == ("same", "parathyroid adenoma")     # an event in the lesion
    s2 = {2: "Histology showed granular parakeratosis (GP) with Candida.", 3: "Final: GP with concomitant candidiasis."}
    assert check_gold({"final_diagnosis": "granular parakeratosis with concomitant candidiasis", "sentence": 3,
                       "same": True}, "GP with concomitant candidiasis", s2, " ".join(s2.values())) == \
        ("expanded", "granular parakeratosis with concomitant candidiasis")                  # defined in the text


def test_leak_prompt_numbers_sentences_and_captions():
    p = leak_prompt("solitary fibrous tumour", {"sft"}, [(3, "A mass."), (7, "CD34 positive.")], [(1, "H&E.")])
    assert p.splitlines()[:2] == ["Withheld diagnosis: solitary fibrous tumour", "Abbreviations of it: SFT"]
    assert "[S3] A mass." in p and "[S7] CD34 positive." in p and "[C1] H&E." in p


def test_pixel_duplicates(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(0)
    pattern = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
    other = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
    Image.fromarray(pattern).save(tmp_path / "g1.png")
    Image.fromarray(pattern).resize((128, 96)).save(tmp_path / "h1.png")      # the same picture, re-sized
    Image.fromarray(other).save(tmp_path / "h2.png")                          # looks alike, other pixels
    Image.new("RGB", (64, 48), (200, 10, 10)).save(tmp_path / "g2.png")         # flat pictures: every flat
    Image.new("RGB", (64, 48), (10, 200, 10)).save(tmp_path / "h3.png")         # picture hashes alike
    emb = np.array([[1, 0, 0], [0.999, 0.04, 0], [0.99, 0.1, 0], [0, 1, 0], [0, 0.999, 0.04]], np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    graph = pd.DataFrame({"file": ["g1.png", "g2.png"], "case_id": ["G1", "G2"], "relpath": ["g1.png", "g2.png"],
                          "emb_row_0": [0, 3]})
    held = pd.DataFrame({"file": ["h1.png", "h2.png", "h3.png"], "case_id": ["T1", "T2", "T3"],
                         "relpath": ["h1.png", "h2.png", "h3.png"], "emb_row_0": [1, 2, 4]})
    d = pixel_duplicates(held, graph, [emb], tmp_path)
    assert list(d["file"]) == ["h1.png"] and d["graph_case_id"].iat[0] == "G1" and d["hamming"].iat[0] <= 10


def test_step_9_end_to_end(tmp_path):
    from test_extract import FakeVLLM
    from test_graph import _chain
    extra = {
        # test case: a marker sentence, an old synonym the masking cannot know (the leak check finds it), the diagnosis
        "PMC200002_01": " Spindle cells were positive for CD34 and negative for S100."
                        " Older reports would call it a haemangiopericytoma. A HINDSIGHT honeycomb change was seen."
                        " The final diagnosis was solitary fibrous tumour.",
        # dev case where every check names another word: still leaking after three rounds, dropped
        "PMC100001_02": " A STUBBORN remark on xanthoma, fibroma, myxoma and chondroma."
                        " The final diagnosis was cutaneous amyloidosis.",
    }
    captions = {"PMC200002_f1_A_1_3.webp": "Solitary fibrous tumour, follow-up biopsy (H&E).",
                "PMC200002_f2_A_1_2.webp": "Histopathology showing spindle cells, solitary fibrous tumour (H&E, x200)."}
    _chain(tmp_path, extra_text=extra, captions=captions, move={"PMC100001_02": "dev"})
    t = tmp_path
    out = t / "bench"
    mesh = ["--mesh-desc", DATA / "mesh_desc_sample.xml.gz", "--mesh-supp", DATA / "mesh_supp_sample.xml.gz"]

    def run9(*extra_args):
        server = FakeVLLM("response_format")
        try:
            p = subprocess.run([sys.executable, str(ROOT / "scripts/09_build_benchmark.py"), *map(str, [
                "--selection-dir", t / "sel", "--text-dir", t / "text", "--split-dir", t / "split",
                "--extract-dir", t / "ext", "--encode-dir", t / "enc", "--image-model", "toy", "--multicare-dir", t / "mc",
                "--out-dir", out, "--base-url", server.url, "--model", "fake", "--concurrency", "2", *extra_args])],
                capture_output=True, text=True)
        finally:
            server.close()
        assert p.returncode == 0, p.stderr + p.stdout
        recs = [json.loads(x) for x in (out / "benchmark_test.jsonl").read_text().splitlines()]
        return {x["case_id"]: x for x in recs}, server.requests

    recs, sent = run9(*mesh)
    r = recs["PMC200002_01"]
    q = r["query"]
    assert "CD34" in q["text"] and "solitary fibrous" not in q["text"].lower() and "pericytoma" not in q["text"]
    caps = [i["caption"] for i in q["images"]]
    assert caps and not any("solitary fibrous" in c.lower() for c in caps) and any(MASK in c for c in caps)
    assert r["masking"]["leak_check"] == "repaired"
    assert [t["words"] for t in r["masking"]["leak_terms"]] == ["haemangiopericytoma"]
    assert f"Older reports would call it a {MASK}." in q["text"]                    # the rest of the sentence stays
    assert f"The final diagnosis was {MASK}." in q["text"]                           # masked in place, not hidden
    assert r["masking"]["hidden_sentences"] == [] and r["masking"]["masked_sentences"]
    assert r["gold"]["gold_check"] == "same" and r["gold"]["extracted_diagnosis"] == "solitary fibrous tumour"
    assert "honeycomb change" in q["text"]                                          # a finding, claim rejected
    assert ("honeycomb change", "judged_finding") in {(x["words"], x["reason"]) for x in r["masking"]["leak_rejected"]}
    assert [t["how"] for t in r["masking"]["leak_terms"]] == ["synonym"]
    assert r["gold"]["final_diagnosis"] == "solitary fibrous tumour" and r["gold"]["mesh_uis"] == ["D054364"]
    assert {"D009370", "D009369"} <= set(r["gold"]["ancestor_uis"])
    gold = {m["marker"]: m["result"] for m in r["gold"]["markers"]}
    assert gold.get("CD34") == "positive" and gold.get("S100") == "negative"
    assert {(m["marker"], m["result"]) for m in q["visible_markers"]} >= {("CD34", "positive")}
    assert all("emb_row_toy" in i for i in q["images"])
    ex = pd.read_csv(out / "exclusions.csv")
    assert ex.set_index("case_id").at["PMC100001_02", "reason"] == "leak_not_repaired"
    assert ex.set_index("case_id").at["PMC100001_02", "detail"] == "myxoma"          # what round 3 still found
    terms = pd.read_csv(out / "leak_terms.csv")
    assert "haemangiopericytoma" in set(terms["words"])
    assert "PMC100001_02" not in (out / "benchmark_dev.jsonl").read_text()
    sheet = pd.read_csv(out / "review_test.csv", encoding="utf-8-sig")
    assert "PMC200002_01" in set(sheet["case_id"]) and {"gold_mesh_ok", "still_reveals", "hid_evidence"} <= set(sheet.columns)
    row = sheet.set_index("case_id").loc["PMC200002_01"]
    assert row["masked_words"] == "haemangiopericytoma" and "solitary fibrous tumour" in row["changed_sentences"]
    assert row["review_id"] == "R001" and row["gold_check"] == "same"
    sheet.to_csv(t / "reviewed.csv", index=False)
    rep = (out / "benchmark_report.md").read_text()
    assert "Leak check" in rep and "leak_not_repaired 1" in rep
    # run again: the leak-check answers come from the cache, no request is sent, the result is the same
    again, sent = run9(*mesh, "--review-exclude", t / "reviewed.csv")
    assert not sent and again == recs
    assert len(pd.read_csv(out / "review_test.csv", encoding="utf-8-sig")) == 0          # reviewed cases are not drawn
    # without the leak check and without MeSH: nothing hidden beyond step 5, the gold stays text
    plain, sent = run9("--no-leak-check")
    assert not sent and plain["PMC200002_01"]["masking"]["leak_check"] == "skipped"
    assert "pericytoma" in plain["PMC200002_01"]["query"]["text"]
    assert plain["PMC200002_01"]["gold"]["concepts"][0]["mesh_ui"] is None
