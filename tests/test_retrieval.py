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

from pathographrag import retrieval as R  # noqa: E402

DATA = ROOT / "tests" / "data"


# ---------------------------------------------------------------------------
# A small knowledge base
# ---------------------------------------------------------------------------
class FakeVocab:
    """D1 (GIST) and D2 (leiomyoma) are siblings under P_mes (depth 3); D3 (schwannoma) sits under P_nerve
    (depth 3). Organs: stomach and intestine under the GI tract."""
    PARENTS = {"D1": ["P_mes"], "D2": ["P_mes"], "D3": ["P_nerve"], "P_mes": ["P_top"], "P_nerve": ["P_top"],
               "O_stomach": ["O_gi"], "O_intestine": ["O_gi"]}
    DEPTH = {"P_top": 1, "P_mes": 3, "P_nerve": 3, "D1": 4, "D2": 4, "D3": 4}

    name = {"P_mes": "Smooth Muscle and Stromal Tumors", "P_nerve": "Nerve Sheath Neoplasms", "P_top": "Neoplasms"}

    def parents(self, ui):
        return list(self.PARENTS.get(ui, []))

    def depth(self, ui):
        return self.DEPTH.get(ui, 0)


def toy_graph():
    cases = pd.DataFrame({
        "case_id": ["G1", "G2", "G3", "G4", "G5", "G6"],
        "final_diagnosis": ["gastric gastrointestinal stromal tumour", "leiomyoma", "schwannoma",
                            "gastrointestinal stromal tumour", "canine sarcoma", None],
        "veterinary": [False, False, False, False, True, False],
        "primary_site": ["stomach", "stomach", "stomach", "small intestine", "skin", None]})
    dx = pd.DataFrame({"src": ["G1", "G2", "G3", "G4", "G5"], "dst": ["D1", "D2", "D3", "D1", "TXT:canine sarcoma"],
                       "role": "final", "part": 0, "text": "x", "link_method": ["exact", "exact", "exact", "fuzzy", "text"]})
    images = pd.DataFrame({
        "file": ["g1a", "g1b", "g2a", "g3a", "g4a", "g5a"], "case_id": ["G1", "G1", "G2", "G3", "G4", "G5"],
        "caption": ["spindle cells (H&E)", "DOG1 positive", "smooth muscle bundles", "Antoni A areas", "", "dog"],
        "stain_primary": ["h&e", "ihc", "h&e", "h&e", "unknown", "h&e"],
        "image_kind": ["micrograph"] * 6, "emb_row": [0, 1, 2, 3, 4, 5], "image_ok": True})
    chunks = pd.DataFrame({
        "chunk_id": ["G1#c1", "G1#c2", "G2#c1", "G3#c1", "G4#c1"], "case_id": ["G1", "G1", "G2", "G3", "G4"],
        "order": [0, 1, 0, 0, 0],
        "text": ["A gastric mass of spindle cells.", "Tumour cells expressed DOG1 and CD117.",
                 "Desmin and SMA were positive.", "S100 was diffusely positive.", "A small bowel mass."],
        "emb_row": [0, 1, 2, 3, 4]})
    markers = pd.DataFrame([("G1", "CD117", "positive"), ("G1", "DOG1", "positive"), ("G1", "CD34", "positive"),
                            ("G2", "desmin", "positive"), ("G2", "CD117", "negative"), ("G2", "DOG1", "negative"),
                            ("G3", "S100", "positive"), ("G3", "CD117", "negative"), ("G4", "CD117", "positive"),
                            ("G5", "CD117", "positive")], columns=["case_id", "marker", "result"])
    return {"nodes": {"Case": cases, "Image": images, "Chunk": chunks,
                      "Diagnosis": pd.DataFrame({"diagnosis": ["D1", "D2", "D3"],
                                                 "name": ["GIST", "Leiomyoma", "Neurilemmoma"]})},
            "edges": {"DIAGNOSED_WITH": dx,
                      "LOCATED_IN": pd.DataFrame({"src": ["G1", "G2", "G3", "G4"],
                                                  "dst": ["O_stomach", "O_stomach", "O_stomach", "O_intestine"]}),
                      "HAS_FINDING": pd.DataFrame({"src": ["G1", "G2"], "dst": ["spindle cell", "spindle cell"]}),
                      "SHOWS": pd.DataFrame({"src": ["g3a"], "dst": ["antoni a area"]})},
            "case_markers": markers}


@pytest.fixture()
def kb():
    return R.KnowledgeBase(toy_graph())


def test_knowledge_base_keeps_diagnosed_human_cases(kb):
    assert kb.ids == ["G1", "G2", "G3", "G4"]
    assert kb.dx_specific["G4"] == ["D1"] and kb.dx_key["G1"] == "D1" and kb.dx_name["G2"] == "Leiomyoma"
    assert set(kb.findings["case_id"]) == {"G1", "G2", "G3"}                 # G3's comes from its image
    docs = dict(zip(kb.ids, kb.documents()))
    assert docs["G1"].startswith("A gastric mass of spindle cells. Tumour cells expressed") and "DOG1 positive" in docs["G1"]
    assert R.KnowledgeBase(toy_graph(), include_undiagnosed=True).n == 5


def test_rank_helpers():
    ix, sc = R.top_k(np.array([0.1, 0.5, 0.5, -1.0, 0.0]), 3, floor=0)
    assert list(ix) == [1, 2, 0] and list(sc) == [0.5, 0.5, 0.1]
    assert len(R.top_k(np.full(3, -np.inf, np.float32), 5)[0]) == 0
    sims = np.array([[0.1, 0.9, 0.3, 0.2], [0.5, 0.0, 0.7, 0.1]])
    assert R.segment_max(sims, np.array([0, 2])).tolist() == [[0.9, 0.3], [0.5, 0.7]]
    s = R.rrf({"a": ["x", "y"], "b": ["y", "z"]}, k=1)
    assert s["y"] == pytest.approx(1 / 3 + 1 / 2) and max(s, key=s.get) == "y"
    order, _ = R.fuse({"a": ["x", "y"], "b": ["x", "y"]}, k=1, agree={"x": 0, "y": 1}, contra={"x": 2, "y": 1})
    assert order == ["y", "x"]                                               # x contradicts more than it agrees
    order, _ = R.fuse({"a": ["x", "y"], "b": ["x", "y"]}, k=1, agree={}, contra={"x": 2}, demote=None)
    assert order == ["x", "y"]
    keys = {"a": "D1", "b": "D1", "c": "D1", "d": "D2"}
    assert R.diversity_cap(["a", "b", "c", "d"], keys, cap=2) == ["a", "b", "d", "c"]
    assert R.diversity_cap(["a", "b", "c", "d"], keys, cap=0) == ["a", "b", "c", "d"]
    assert R.diversity_cap(["a", "b", "c", "d"], keys, cap=1, depth=2) == ["a", "d", "b", "c"]


def test_graph_retriever(kb):
    g = R.GraphRetriever(kb, organ_parents=FakeVocab().parents)
    s, agree, contra = g.score({"CD117": "positive", "DOG1": "positive", "CD34": "tested"}, {"spindle cell"}, "O_stomach")
    ix, _ = R.top_k(s, 10, floor=0)
    assert [kb.ids[i] for i in ix][:2] == ["G1", "G4"]
    assert agree[kb.index["G1"]] == 2 and contra[kb.index["G2"]] == 2 and contra[kb.index["G3"]] == 1
    assert s[kb.index["G2"]] < s[kb.index["G3"]] < s[kb.index["G4"]]       # two contradictions cost more than one
    s2, _, _ = g.score({}, (), "O_gi")                                       # the parent organ: half weight to both
    assert s2[kb.index["G1"]] > 0 and s2[kb.index["G4"]] > 0 and s2[kb.index["G1"]] == s2[kb.index["G2"]]
    s4, _, _ = g.score({"CD117": "positive"})                                 # a tie: the closer profile first
    assert [kb.ids[i] for i in R.top_k(s4, 5, floor=0)[0]] == ["G4", "G1"]
    s3, _, _ = g.score({"vimentin": "positive"}, {"antoni a area"}, None)
    assert [kb.ids[i] for i in R.top_k(s3, 5, floor=0)[0]] == ["G3"]


def test_image_and_dense_retrievers(kb):
    emb = np.eye(6, dtype=np.float16)
    img = R.ImageRetriever(kb, emb)
    s = img.score([(emb[1], "micrograph", "ihc")])
    assert kb.ids[int(np.argmax(s))] == "G1" and s[kb.index["G2"]] == -np.inf   # only IHC images compared
    s = img.score([(emb[2], "micrograph", "h&e")])
    assert kb.ids[int(np.argmax(s))] == "G2" and s[kb.index["G4"]] == -np.inf   # G4's stain is unknown
    s = img.score([(emb[4], None, "unknown")])                               # unspecific: compared with all
    assert kb.ids[int(np.argmax(s))] == "G4" and np.isfinite(s).all()
    assert np.isinf(img.score([]).astype(float)).all()
    ch = np.eye(5, dtype=np.float16)
    dense = R.DenseRetriever(kb, ch, block=1)
    s = dense.score(np.stack([ch[0], ch[1]]))                                # both of G1's chunks
    assert s[kb.index["G1"]] == pytest.approx(1.0) and s[kb.index["G2"]] == pytest.approx(0.0)
    s = dense.score(np.stack([ch[0], ch[2]]))
    assert s[kb.index["G1"]] == pytest.approx(0.5) and s[kb.index["G2"]] == pytest.approx(0.5)
    both = dense.scores(np.stack([ch[0], ch[2], ch[2]]))                     # best question chunk, not the mean
    assert both["max"][kb.index["G1"]] == pytest.approx(1.0) and both["mean"][kb.index["G1"]] == pytest.approx(1 / 3)
    assert np.isinf(dense.scores(np.zeros((0, 5)))["max"]).all()


def test_bm25():
    docs = ["spindle cells positive for DOG1 and CD117", "spindle cells positive for desmin", "a skin rash", ""]
    b = R.BM25(docs)
    s = b.score("The spindle cells were DOG1 positive")
    assert int(np.argmax(s)) == 0 and s[2] == 0 and s[3] == 0 and s[1] > 0
    assert not b.score("the of and").any() and not b.score("").any()
    one = R.BM25(["dog1 dog1 dog1 tumour", "dog1 tumour"])
    assert one.score("dog1")[0] > one.score("dog1")[1]                       # term frequency counts, saturating


def test_diagnosis_matcher(kb):
    m = R.DiagnosisMatcher(kb, FakeVocab())
    rec = {"gold": {"final_diagnosis": "GIST", "primary_site": "stomach",
                    "concepts": [{"text": "GIST", "mesh_ui": "D1", "method": "exact"}]}}
    g = m.gold(rec)
    assert [m.level(g, c) for c in ["G1", "G2", "G3", "G4"]] == [2, 1, 0, 2]    # G2: sibling under a deep parent
    assert m.in_kb(g)
    g = m.gold({"gold": {"final_diagnosis": "leiomyoma of the stomach", "concepts": []}})
    assert m.level(g, "G2") == 1 and m.level(g, "G1") == 0 and not m.in_kb(g)   # retrieved name is broader
    g = m.gold({"gold": {"final_diagnosis": "schwannoma", "concepts": []}})
    assert m.level(g, "G3") == 2 and m.in_kb(g) and m.same(g, "G3") and not m.same(g, "G2")
    g = m.gold({"gold": {"final_diagnosis": "gastrointestinal stromal tumour", "primary_site": None,
                         "concepts": [{"text": "x", "mesh_ui": "D1", "method": "general"}]}})
    assert m.level(g, "G1") == 2                                             # text: every gold word is there
    g = m.gold({"gold": {"final_diagnosis": "neural sheath tumour", "concepts": [{"text": "x", "mesh_ui": "P_nerve",
                                                                                "method": "general"}]}})
    assert m.level(g, "G3") == 1 and m.level(g, "G1") == 0                   # the gold is the retrieved case's parent
    g = m.gold(rec)
    assert [m.explain(g, c)[1] for c in ["G1", "G2", "G3"]] == ["same_mesh", "mesh_sibling", ""]
    assert m.explain(m.gold({"gold": {"final_diagnosis": "schwannoma", "concepts": []}}), "G3") == (2, "same_words")
    assert m.explain(m.gold({"gold": {"final_diagnosis": "leiomyoma of the stomach", "concepts": []}}), "G2")[1] == \
        "broader_name"
    assert m.names_gold(g, "gastrointestinal stromal tumor") and m.names_gold(g, "GIST, high risk")
    assert not m.names_gold(g, "leiomyoma") and not m.names_gold(g, None) and not m.names_gold(g, " ")
    assert R.words_visible("leiomyoma", "Smooth muscle cells: a leiomyoma.") and not R.words_visible("leiomyoma", "smooth")
    assert R.words_visible("GIST", "a gastrointestinal stromal tumour")      # spelled out
    assert R.first_hit([0, 1, 2], 2) == 3 and R.first_hit([0, 1], 2) is None and R.first_hit([0, 1], 1) == 2
    assert R.cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    assert R.cohen_kappa([0, 2, 0, 2], [2, 0, 2, 0]) < 0 and R.cohen_kappa([0, 1], [0, 1], "linear") == pytest.approx(1.0)
    assert R.cohen_kappa([2, 1, 0, 0], [2, 2, 0, 0], "linear") > R.cohen_kappa([2, 1, 0, 0], [2, 2, 0, 0])
    lo, hi = R.wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8


def test_fusion_grid_matches_fuse():
    rng = np.random.default_rng(1)
    pool = [f"c{i:03d}" for i in range(60)]
    names = ["a", "b", "c"]
    qs, sames = [], []
    for _ in range(40):
        qs.append({n: list(rng.choice(pool, size=int(rng.integers(0, 25)), replace=False)) for n in names})
        sames.append(set(rng.choice(pool, size=5, replace=False)))
    ranks, same, cand = R.rank_tensor(qs, names, sames)
    for w, k in [((1, 1, 1), 60), ((2, 0.5, 0), 10), ((0, 0, 1), 30)]:
        hit, rr = R.fused_hits(ranks, same, w, k)
        for qi, (lq, sq) in enumerate(zip(qs, sames)):
            order, _ = R.fuse({n: lq[n] for n, wi in zip(names, w) if wi}, k, dict(zip(names, w)), demote=None)
            first = next((i for i, c in enumerate(order[:10], 1) if c in sq), None)
            assert hit[qi] == (first is not None) and rr[qi] == pytest.approx(1 / first if first else 0.0)
    assert ranks.shape[:2] == (40, 3) and all(c == sorted(c) for c in cand)


class ReviewVocab(FakeVocab):
    """A corner of MeSH for the rules learnt from the first scorer review."""
    PARENTS = {"NHL": ["LYM"], "TCL": ["NHL"], "DLBCL": ["NHL"], "LPS": ["ADI"], "MLPS": ["LPS"], "CARC": ["GLAND"],
               "SCLC": ["CARC"], "ADENO": ["GLAND"], "LUNGAD": ["ADENO"], "MEL": ["NEVI"], "LYM": ["TOP"],
               "ADI": ["TOP"], "GLAND": ["TOP"], "NEVI": ["TOP"], "PHY": ["FIB"], "FIB": ["TOP"]}
    DEPTH = {"TOP": 1, "LYM": 3, "NHL": 4, "TCL": 5, "DLBCL": 5, "ADI": 3, "LPS": 4, "MLPS": 5, "GLAND": 3,
             "CARC": 4, "SCLC": 5, "ADENO": 4, "LUNGAD": 5, "NEVI": 3, "MEL": 4, "FIB": 3, "PHY": 4}
    name = {"CARC": "Carcinoma", "GLAND": "Neoplasms, Glandular and Epithelial", "TOP": "Neoplasms",
            "ADI": "Neoplasms, Adipose Tissue"}


def test_matcher_rules_from_the_review():
    rows = [  # case, diagnosis, [(concept, method, part)]
        ("K1", "primary anal canal DLBCL", [("DLBCL", "general", 0)]),
        ("K2", "dedifferentiated liposarcoma", [("LPS", "exact", 0)]),
        ("K3", "T-cell lymphoma", [("TCL", "exact", 0)]),
        ("K4", "small cell neuroendocrine carcinoma with a high-grade urothelial carcinoma component",
         [("SCLC", "fuzzy", 0), ("CARC", "general", 1)]),
        ("K5", "hypercalcemic small cell carcinoma (large cell subtype)", [("SCLC", "exact", 0)]),
        ("K6", "myxoid liposarcoma", [("MLPS", "exact", 0)]),
        ("K7", "leiomyosarcoma of the bone", []),
        ("K8", "malignant melanoma with metastases", [("MEL", "exact", 0)]),
        ("K9", "adenocarcinoma", [("ADENO", "exact", 0)]),
        ("K10", "colon adenocarcinoma", [("ADENO", "general", 0)]),
        ("K11", "Borderline Phyllodes Tumor with a Pleomorphic Liposarcoma Component", [("PHY", "exact", 0),
                                                                                         ("LPS", "exact", 1)]),
        ("K12", "neuroendocrine carcinoma", []),
        ("K13", "gastric DLBCL", [("DLBCL", "general", 0)])]
    cases = pd.DataFrame({"case_id": [r[0] for r in rows], "final_diagnosis": [r[1] for r in rows], "veterinary": False})
    dx = pd.DataFrame([{"src": c, "dst": u, "role": "final", "part": pt, "text": "", "link_method": m}
                       for c, _, links in rows for u, m, pt in links])
    kb = R.KnowledgeBase({"nodes": {"Case": cases}, "edges": {"DIAGNOSED_WITH": dx}})
    m = R.DiagnosisMatcher(kb, ReviewVocab())

    def gold(dx, *concepts):
        return m.gold({"gold": {"final_diagnosis": dx, "concepts": [{"mesh_ui": u, "method": me} for u, me in concepts]}})
    cases_ = [  # gold, retrieved, (level, rule): the review's verdicts
        (gold("Primary gastric diffuse large B-cell lymphoma", ("DLBCL", "general")), "K1", (2, "same_entity")),
        (gold("well-differentiated liposarcoma", ("LPS", "exact")), "K2", (1, "qualifier_conflict")),
        (gold("NHL", ("NHL", "exact")), "K3", (2, "more_specific_mesh")),
        (gold("high grade urothelial carcinoma", ("CARC", "general")), "K4", (1, "secondary_part")),
        (gold("endometrial clear cell carcinoma", ("CARC", "general")), "K5", (0, "")),    # Carcinoma is an umbrella
        (gold("paratesticular dedifferentiated liposarcoma", ("LPS", "general")), "K6", (1, "mesh_near")),
        (gold("uterine diffuse leiomyomatosis"), "K7", (1, "shared_root")),
        (gold("achromic melanoma", ("MEL", "general")), "K8", (2, "same_entity")),
        (gold("moderately differentiated lung adenocarcinoma", ("LUNGAD", "exact")), "K9", (1, "mesh_near")),
        (gold("adenocarcinoma of the seminal vesicles", ("ADENO", "general")), "K10", (1, "mesh_near")),  # other organ
        (gold("phyllodes tumor"), "K11", (2, "same_words")),
        (gold("liposarcoma", ("LPS", "exact")), "K11", (1, "secondary_part")),
        (gold("neuroendocrine tumor (NET)"), "K12", (0, "")),                         # tumour is not carcinoma
        (gold("gastric DLBCL", ("DLBCL", "general")), "K13", (2, "same_words")),
    ]
    got = [m.explain(g, c) for g, c, _ in cases_]
    assert got == [want for _, _, want in cases_]
    assert m.in_kb(gold("NHL", ("NHL", "exact")))                               # through a more specific case
    assert m.explain_text(gold("NHL", ("NHL", "exact")), "peripheral T-cell lymphoma", [("TCL", "fuzzy", 0.0)]) == \
        (2, "more_specific_mesh")                                                # an answer, not a case
    assert m.explain_text(gold("phyllodes tumor"), "benign phyllodes tumor") == (2, "same_words")
    assert m.explain_text(gold("phyllodes tumor"), " ") == (0, "")
    assert not m.in_kb(gold("endometrial clear cell carcinoma", ("CARC", "general")))
    assert R.disease_parts("Lymphoma, diffuse large B-cell") == ["Lymphoma, diffuse large B-cell"]
    assert len(R.disease_parts("NEC with a urothelial carcinoma component")) == 2


def test_question_helpers():
    rec = {"case_id": "T1", "query": {
        "sentences": [{"sent_id": 1, "text": "A gastric mass."}, {"sent_id": 3, "text": "Consistent with [diagnosis withheld]."}],
        "text": "A gastric mass. Consistent with [diagnosis withheld].",
        "images": [{"file": "a", "caption": "[caption withheld]", "stain_primary": "h&e", "image_kind": "micrograph",
                    "emb_row_conch": 7},
                   {"file": "b", "caption": "Spindle cells, [diagnosis withheld] (H&E).", "stain_primary": "h&e",
                    "image_kind": "micrograph", "emb_row_conch": -1}]}}
    assert R.clean_text("Consistent with [diagnosis withheld].") == "Consistent with ."
    s = R.query_sentences([rec])
    assert s["sent_id"].tolist() == [1, 3] and "[diagnosis withheld]" in s["text"].iat[1]   # the LLM sees the mask
    im = R.query_images([rec], "conch")
    assert im["caption"].tolist() == ["", "Spindle cells, [diagnosis withheld] (H&E)."] and im["emb_row"].tolist() == [7, -1]
    ch = R.query_chunks([rec])
    assert ch["text"].tolist() == ["A gastric mass. Consistent with ."] and ch["chunk_id"].iat[0] == "T1#q1"
    doc = R.query_document(rec)
    assert "withheld" not in doc and "Spindle cells" in doc


# ---------------------------------------------------------------------------
# Steps 10a and 10b end to end on the fixture
# ---------------------------------------------------------------------------
def test_step_10_end_to_end(tmp_path):
    from test_benchmark import MASK
    from test_extract import FakeVLLM
    from test_graph import _chain
    extra = {"PMC200002_01": " Spindle cells were positive for CD34 and negative for S100."
                             " The final diagnosis was solitary fibrous tumour."}
    captions = {"PMC200002_f2_A_1_2.webp": "Histopathology showing spindle cells, solitary fibrous tumour (H&E, x200)."}
    _chain(tmp_path, extra_text=extra, captions=captions)
    t = tmp_path
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True)  # noqa: E731
    mesh = ["--mesh-desc", DATA / "mesh_desc_sample.xml.gz", "--mesh-supp", DATA / "mesh_supp_sample.xml.gz"]
    server = FakeVLLM("response_format")
    try:
        p = run(ROOT / "scripts/09_build_benchmark.py", "--selection-dir", t / "sel", "--text-dir", t / "text",
                "--split-dir", t / "split", "--extract-dir", t / "ext", "--encode-dir", t / "enc", "--image-model", "toy",
                "--multicare-dir", t / "mc", "--out-dir", t / "bench", "--base-url", server.url, "--model", "fake",
                "--concurrency", "2", *mesh)
        assert p.returncode == 0, p.stderr + p.stdout
        q = t / "queries"
        before = len(server.requests)
        p = run(ROOT / "scripts/10a_prepare_queries.py", "--benchmark-dir", t / "bench", "--out-dir", q,
                "--splits", "test", "--base-url", server.url, "--model", "fake", "--concurrency", "2",
                "--text-model", "toy", "--device", "cpu")
        assert p.returncode == 0, p.stderr + p.stdout
        sent = list(server.requests)[before:]
    finally:
        server.close()
    users = [b["messages"][-1]["content"] for b in sent]
    assert users and not any("solitary fibrous" in u.lower() for u in users)          # only the masked question is read
    assert any(MASK in u for u in users)
    qm = pd.read_parquet(q / "query_markers.parquet")
    assert {("CD34", "positive"), ("S100", "negative")} <= set(zip(qm["marker"], qm["result"]))
    chunks = pd.read_parquet(q / "query_chunks.parquet")
    assert len(np.load(q / "query_chunks_toy.npy")) == len(chunks) and not chunks["text"].str.contains("withheld").any()
    rep = (q / "query_report.md").read_text()
    assert "precision 100.0%" in rep and "recall 100.0%" in rep

    out = t / "retrieval"
    args = [ROOT / "scripts/10b_retrieve.py", "--benchmark-dir", t / "bench", "--queries-dir", q, "--graph-dir", t / "graph",
            "--encode-dir", t / "enc", "--image-model", "toy", "--text-model", "toy", "--out-dir", out,
            "--splits", "test", *mesh]
    p = run(*args)
    assert p.returncode == 0, p.stderr + p.stdout
    fz = pd.read_parquet(out / "fused_test.parquet")
    top = fz[(fz["case_id"] == "PMC200002_01") & (fz["rank"] == 1)].iloc[0]
    assert top["kb_case_id"] == "PMC100001_01" and top["level"] == 2 and top["n_agree"] >= 2 and top["n_contra"] == 0
    assert pd.notna(top["rank_graph"]) and pd.notna(top["rank_bm25"])
    ev = pd.read_parquet(out / "eval_test.parquet").set_index("case_id")
    assert ev.at["PMC200002_01", "final_same"] == 1 and ev.at["PMC200002_01", "gold_in_kb"]
    assert ev.at["PMC200002_01", "graph_oracle_same"] == 1
    runs = pd.read_parquet(out / "runs_test.parquet")
    assert {"graph", "graph_oracle", "image", "bm25", "dense", "rrf", "rrf_demote", "final"} <= set(runs["list"])
    graph_ids = set(pd.read_parquet(t / "graph" / "nodes" / "Case.parquet")["case_id"])
    assert set(runs["kb_case_id"]) <= graph_ids                                   # only graph cases are retrieved
    rep = (out / "retrieval_report.md").read_text()
    assert "## test" in rep and "Fusion without one retriever" in rep and "**HIT**" in rep
    assert "Leak signal" in rep and "Which rule decided" in rep
    assert {"dense", "dense_max"} <= set(runs["list"]) and "dense (best question chunk)" in rep
    sheet = pd.read_csv(out / "review_matcher_test.csv", encoding="utf-8-sig")
    key = pd.read_csv(out / "review_matcher_test_key.csv", encoding="utf-8-sig")
    assert len(sheet) >= 1 and "auto" not in sheet.columns and {"human", "gold_diagnosis", "retrieved_diagnosis"} <= \
        set(sheet.columns) and list(key["review_id"]) == list(sheet["review_id"]) and set(key["auto"]) <= \
        {"same", "related", "other"}
    assert (out / "leak_signal_test.csv").exists()
    # a filled sheet (here: a person who agrees with the scorer) checked by step 10d
    filled = sheet.assign(human=key["auto"].values)
    filled.to_csv(t / "filled.csv", index=False, encoding="utf-8-sig")
    p = run(ROOT / "scripts/10d_check_scorer.py", "--benchmark-dir", t / "bench", "--graph-dir", t / "graph",
            "--review", t / "filled.csv", "--key", out / "review_matcher_test_key.csv", "--out", out / "check.md", *mesh)
    assert p.returncode == 0, p.stderr + p.stdout
    check = (out / "check.md").read_text()
    assert f"Agreement {len(filled)}/{len(filled)} (100%)" in check and "## Scorer that made the sheet" in check
    filled.assign(human="maybe").to_csv(t / "bad.csv", index=False, encoding="utf-8-sig")
    p = run(ROOT / "scripts/10d_check_scorer.py", "--benchmark-dir", t / "bench", "--graph-dir", t / "graph",
            "--review", t / "bad.csv", "--out", out / "bad.md")
    assert p.returncode != 0 and "no valid `human`" in p.stderr + p.stdout
    # same settings again: same lists
    p = run(*args)
    assert p.returncode == 0 and pd.read_parquet(out / "fused_test.parquet").equals(fz)
    # step 11: answers with and without past cases, scored and checked
    server = FakeVLLM("response_format")
    try:
        p = run(ROOT / "scripts/11_answer.py", "--benchmark-dir", t / "bench", "--retrieval-dir", out, "--queries-dir", q,
                "--graph-dir", t / "graph", "--out-dir", t / "answers", "--split", "test", "--base-url", server.url,
                "--model", "fake", "--concurrency", "2", "--conditions", "fused_revise,none,bm25,fused,bm25_revise", *mesh)
        assert p.returncode == 0, p.stderr + p.stdout
        sent = list(server.requests)
        p = run(ROOT / "scripts/11_answer.py", "--benchmark-dir", t / "bench", "--retrieval-dir", out,
                "--graph-dir", t / "graph", "--out-dir", t / "answers_x", "--split", "test", "--base-url", server.url,
                "--model", "fake", "--conditions", "fused_revise", *mesh)
        assert p.returncode != 0 and "add none" in p.stderr + p.stdout
    finally:
        server.close()
    users = [b["messages"][-1]["content"] for b in sent if b["messages"][-1]["content"].startswith("Question case")]
    assert len(users) >= 3 and any("[E1] Diagnosis: solitary fibrous tumour" in u for u in users)
    assert any("Their diagnoses: solitary fibrous tumour (E1" in u and "Markers as in this patient: CD34+" in u
               for u in users)                                                    # the structured evidence pack
    assert any("No past cases are given" in u and "solitary fibrous" not in u.lower() for u in users)
    ans = pd.read_parquet(t / "answers" / "answers_test.parquet").set_index(["case_id", "condition"])
    f, nq = ans.loc[("PMC200002_01", "fused")], ans.loc[("PMC200002_01", "none")]
    assert f["correct"] and f["rule"] in ("same_mesh", "same_words") and f["follows_case"] and f["gold_shown"]
    assert list(f["past_cases_used"]) == ["E1"] and f["all_supported"] and f["cites_question"]       # E42 does not exist
    assert not nq["correct"] and nq["n_missing_source"] == 1 and not nq["all_supported"] and not nq["gold_shown"]
    assert ans.loc[("PMC200002_01", "bm25")]["n_evidence"] >= 1
    rv = [u for u in users if "Your first reading of this case" in u]
    assert len(rv) >= 2 and all("Diagnosis: undifferentiated tumour; differential: leiomyoma" in u for u in rv)
    assert not any("Your first reading" in u and "No past cases" in u for u in users)
    r_ = ans.loc[("PMC200002_01", "fused_revise")]
    assert r_["correct"] and not r_["same_as_question_only"] and r_["n_evidence"] >= 1       # changed: wrong to right
    rep11 = (t / "answers" / "answer_report.md").read_text()
    assert "## Paired comparisons" in rep11 and "PathoGraphRAG (fused cases)" in rep11 and "misled" in rep11
    assert "## Second opinion: did the answer change?" in rep11 and "PathoGraphRAG, second opinion vs PathoGraphRAG" in rep11
    asheet = pd.read_csv(t / "answers" / "review_answers_test.csv", encoding="utf-8-sig")
    akey = pd.read_csv(t / "answers" / "review_answers_test_key.csv", encoding="utf-8-sig")
    assert len(asheet) == 1 and "condition" not in asheet.columns and {"answer", "human"} <= set(asheet.columns)
    asheet.assign(human=akey["auto"].values).to_csv(t / "afilled.csv", index=False, encoding="utf-8-sig")
    p = run(ROOT / "scripts/10d_check_scorer.py", "--benchmark-dir", t / "bench", "--graph-dir", t / "graph",
            "--review", t / "afilled.csv", "--key", t / "answers" / "review_answers_test_key.csv",
            "--out", t / "acheck.md", *mesh)
    assert p.returncode == 0, p.stderr + p.stdout
    assert "Agreement 1/1 (100%)" in (t / "acheck.md").read_text()                  # answers are linked and scored again
    # step 12: the LLM judge grades the answers and is checked against the filled sheets
    server = FakeVLLM("response_format")
    try:
        p = run(ROOT / "scripts/12_judge.py", "--benchmark-dir", t / "bench",
                "--answers", f"small={t / 'answers' / 'answers_test.parquet'}",
                "--validate", t / "filled.csv", "--validate", t / "afilled.csv", "--key",
                t / "answers" / "review_answers_test_key.csv", "--out-dir", t / "judge", "--base-url", server.url,
                "--selection-dir", t / "sel",
                "--model", "fake", "--concurrency", "2")
        assert p.returncode == 0, p.stderr + p.stdout
        sent = [b["messages"][-1]["content"] for b in server.requests]
    finally:
        server.close()
    judge_prompts = [u for u in sent if u.startswith("Reference diagnosis:")]
    assert judge_prompts and len(judge_prompts) <= len(set(judge_prompts)) + 1     # each pair once (+ the mode probe)
    jd = pd.read_parquet(t / "judge" / "judged_small.parquet").set_index(["case_id", "condition"])
    row = jd.loc[("PMC200002_01", "fused")]
    assert row["judge_level"] == 2 and row["hybrid_level"] == 2 and row["rule_level"] == 2
    assert jd.loc[("PMC200002_01", "none")]["judge_level"] in (0, 1)
    val = pd.read_parquet(t / "judge" / "validation.parquet")
    assert set(val["sheet"]) == {"filled.csv", "afilled.csv"}
    assert val.loc[val["sheet"] == "filled.csv", "rule_level"].isna().all()           # no key: no rule column
    assert val.loc[val["sheet"] == "afilled.csv", "rule_level"].notna().all()
    jrep = (t / "judge" / "judge_report.md").read_text()
    assert "## Against the person" in jrep and "## Answers: small" in jrep and "Rules corrected by the answer sheet" in jrep
    assert "by publication year" in jrep and "PathoGraphRAG, second opinion" in jrep
    server = FakeVLLM("response_format")                                          # again: every answer from the cache
    try:
        p = run(ROOT / "scripts/11_answer.py", "--benchmark-dir", t / "bench", "--retrieval-dir", out, "--queries-dir", q,
                "--graph-dir", t / "graph", "--out-dir", t / "answers", "--split", "test", "--base-url", server.url,
                "--model", "fake", "--conditions", "fused", *mesh)
        assert p.returncode == 0, p.stderr + p.stdout
        assert not [b for b in server.requests if b["messages"][-1]["content"].startswith("Question case")]
    finally:
        server.close()
    # step 13: the textbook baseline, retrieved like the past cases and shown in the know conditions
    corpus = t / "textbooks" / "chunk"
    corpus.mkdir(parents=True)
    snippets = [{"id": "Pathology_Robbins_0", "title": "Pathology_Robbins",
                 "content": "Solitary fibrous tumour is a spindle cell neoplasm; the cells are positive for CD34 and "
                            "STAT6 and negative for S100."},
                {"id": "Pathology_Robbins_1", "title": "Pathology_Robbins",
                 "content": "Leiomyoma is a benign smooth muscle tumour, positive for desmin."},
                {"id": "Anatomy_Gray_0", "title": "Anatomy_Gray", "content": "The pleura lines the thoracic cavity."}]
    (corpus / "Pathology_Robbins.jsonl").write_text("\n".join(json.dumps(x) for x in snippets[:2]), encoding="utf-8")
    (corpus / "Anatomy_Gray.jsonl").write_text(json.dumps(snippets[2]), encoding="utf-8")
    kargs = [ROOT / "scripts/13_knowledge.py", "--corpus-dir", corpus, "--benchmark-dir", t / "bench", "--queries-dir", q,
             "--out-dir", t / "knowledge", "--splits", "test", "--text-model", "toy", "--device", "cpu"]
    p = run(*kargs)
    assert p.returncode == 0, p.stderr + p.stdout
    kn = pd.read_parquet(t / "knowledge" / "knowledge_test.parquet")
    top = kn[(kn["case_id"] == "PMC200002_01") & (kn["rank"] == 1)].iloc[0]
    assert top["snippet_id"] == "Pathology_Robbins_0" and pd.notna(top["rank_bm25"])     # the SFT passage first
    krep = (t / "knowledge" / "knowledge_report.md").read_text()
    assert "A passage mentions every content word of the gold diagnosis" in krep and "Pathology_Robbins" in krep
    p = run(*kargs)                                                              # again: embeddings reused, same lists
    assert p.returncode == 0 and "reused" in p.stdout
    assert pd.read_parquet(t / "knowledge" / "knowledge_test.parquet").equals(kn)
    server = FakeVLLM("response_format")
    try:
        p = run(ROOT / "scripts/11_answer.py", "--benchmark-dir", t / "bench", "--retrieval-dir", out, "--queries-dir", q,
                "--graph-dir", t / "graph", "--out-dir", t / "answers", "--split", "test", "--base-url", server.url,
                "--model", "fake", "--concurrency", "2", "--knowledge-dir", t / "knowledge",
                "--conditions", "none,bm25,fused,bm25_revise,fused_revise,know,know_revise", *mesh)
        assert p.returncode == 0, p.stderr + p.stdout
        ksent = list(server.requests)
        p = run(ROOT / "scripts/11_answer.py", "--benchmark-dir", t / "bench", "--retrieval-dir", out,
                "--graph-dir", t / "graph", "--out-dir", t / "answers_y", "--split", "test", "--base-url", server.url,
                "--model", "fake", "--conditions", "none,know", *mesh)
        assert p.returncode != 0 and "--knowledge-dir" in p.stderr + p.stdout
    finally:
        server.close()
    from pathographrag.answer import ANSWER_SYSTEM, KNOW_HEADER, KNOW_REVISE_NOTE, KNOW_SYSTEM
    systems = [b["messages"][0]["content"] for b in ksent if b["messages"][-1]["content"].startswith("Question case")]
    assert systems and set(systems) == {KNOW_SYSTEM} and ANSWER_SYSTEM not in systems   # the case answers came from the cache
    kusers = [b["messages"][-1]["content"] for b in ksent if b["messages"][-1]["content"].startswith("Question case")]
    assert any(KNOW_HEADER in u and "[E1] Pathology Robbins: Solitary fibrous tumour" in u for u in kusers)
    assert any("Your first reading of this case" in u and u.rstrip().endswith(KNOW_REVISE_NOTE) for u in kusers)
    ans = pd.read_parquet(t / "answers" / "answers_test.parquet").set_index(["case_id", "condition"])
    assert {"none", "fused", "know", "know_revise"} <= set(ans.index.get_level_values("condition"))
    k_ = ans.loc[("PMC200002_01", "know")]
    assert k_["gold_shown"] and k_["gold_shown_at"] == "E1" and not k_["follows_case"] and k_["n_evidence"] >= 1
    rep11 = (t / "answers" / "answer_report.md").read_text()
    assert "## How the textbook RAG (passages) answers use the passages" in rep11
    assert "textbook RAG, second opinion vs question only" in rep11 and "PathoGraphRAG (fused cases) vs textbook RAG" in rep11
    server = FakeVLLM("response_format")
    try:
        p = run(ROOT / "scripts/12_judge.py", "--benchmark-dir", t / "bench",
                "--answers", f"small={t / 'answers' / 'answers_test.parquet'}", "--out-dir", t / "judge_k",
                "--base-url", server.url, "--model", "fake", "--concurrency", "2")
        assert p.returncode == 0, p.stderr + p.stdout
    finally:
        server.close()
    jrep = (t / "judge_k" / "judge_report.md").read_text()
    assert "| textbook RAG |" in jrep and "PathoGraphRAG, second opinion vs textbook RAG, second opinion" in jrep
    # the fusion tuner re-fuses the stored lists; the default combination gives step 10b's RRF result
    p = run(ROOT / "scripts/10c_tune_fusion.py", "--retrieval-dir", out, "--split", "test", "--weights", "0,1",
            "--ks", "60")
    assert p.returncode == 0, p.stderr + p.stdout
    tune = (out / "fusion_tuning.md").read_text()
    assert "| Default (all 1, k 60), all questions | 100.0% | 1.000 |" in tune and "--weights graph=" in tune
    assert len(pd.read_csv(out / "fusion_grid_test.csv")) > 1
