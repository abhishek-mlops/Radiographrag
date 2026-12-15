import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pathographrag import mesh as M  # noqa: E402
from pathographrag.graph import consolidate_markers, finding_key, read_graph  # noqa: E402
from pathographrag.neo4j_load import Neo4jLoader, clean, load_graph, validate  # noqa: E402

DATA = ROOT / "tests" / "data"


@pytest.fixture(scope="module")
def vocab():
    return M.MeshVocab.from_files(DATA / "mesh_desc_sample.xml.gz", DATA / "mesh_supp_sample.xml.gz")


def test_read_mesh_and_hierarchy(vocab, tmp_path):
    assert len(vocab.desc) == 41 and list(vocab.supp["ui"]) == ["C537702", "C999003"]   # only class-3 records
    assert vocab.parents("D002294") == ["D002277"] and vocab.parents("C537702") == ["D009369"]
    assert vocab.is_a_closure(["D002294"]) == [("D002277", "D009370"), ("D002294", "D002277"), ("D009370", "D009369")]
    assert vocab.in_branches("D006528", M.DISEASE_BRANCHES) and not vocab.in_branches("D008168", M.DISEASE_BRANCHES)
    assert M.term_variants("Leukemia, Myeloid, Acute") == {"leukemia myeloid acute", "acute myeloid leukemia"}
    cached = M.MeshVocab.from_files(DATA / "mesh_desc_sample.xml.gz", DATA / "mesh_supp_sample.xml.gz", tmp_path)
    again = M.MeshVocab.from_files(DATA / "mesh_desc_sample.xml.gz", DATA / "mesh_supp_sample.xml.gz", tmp_path)
    assert len(again.desc) == len(cached.desc) and any(tmp_path.glob("mesh_desc_*.parquet"))


@pytest.mark.parametrize("text,ui,method", [
    ("squamous cell carcinoma", "D002294", "exact"),
    ("Squamous cell carcinoma of the tongue", "D002294", "exact"),       # core before 'of'
    ("epidermoid carcinoma", "D002294", "exact"),                        # entry term
    ("carcinoma squamous cell", "D002294", "exact"),                     # inverted form
    ("solitary fibrous tumour of the pleura", "D054364", "exact"),       # British spelling, plural
    ("Birt-Hogg-Dubé syndrome", "C537702", "exact"),                # supplementary record, accent
    ("angiosarcoma (AS)", "D006394", "exact"),
    ("squamos cell carcinoma", "D002294", "fuzzy"),                      # typo
    ("muscle-invasive epithelioid angiosarcoma", "D006394", "general"),  # modifiers dropped
    ("metastatic hepatocellular carcinoma", "D006528", "general"),
    ("xyz disease", None, None),
    # full-run problems (v13)
    ("malignant phyllodes tumor", "D018335", "general"),              # not "Phyllodes Tumor of the Prostate"
    ("noncalcifying epithelial odontogenic tumor", "D009810", "general"),   # not the calcifying one
    ("atrial myxoma", "D009232", "general"),                          # not the familial syndrome record
    ("malignant glomus tumor", "D005919", "general"),                 # the head noun is kept
    ("primary T-cell lymphoma", "D016399", "general"),                # "cell" of T-cell is kept
    ("granulomatosis with polyangiitis (GPA)", "D014890", "exact"),   # linked whole, not split at "with"
    # v14: a general link never lands on a top-level category
    ("phosphaturic mesenchymal tumor", None, None),                   # not "Neoplasms"
    ("cytomegalovirus infection", None, None),                        # not "Infections"
    ("tumor", "D009369", "exact"),                                    # the category itself, written as such
    ("disseminated fungal infection", "D009181", "general"),          # a second-level concept is fine
    ("Paget's disease", None, None),                                  # not just "Disease" (v18)
])
def test_diagnosis_linking(vocab, text, ui, method):
    linker = M.make_linkers(vocab)[0]
    hit = linker.link(text)
    assert (hit["ui"], hit["method"]) == (ui, method) if ui else hit is None
    if hit:
        assert isinstance(hit["ui"], str)


@pytest.mark.parametrize("text,name", [
    ("left upper lobe of the lung", "Lung"), ("pulmonary", "Lung"), ("pulmonary nodule", "Lung"),
    ("right kidney mass", "Kidney"), ("thyroid", "Thyroid Gland"), ("pleural", "Pleura"), ("cells", None),
    ("retroperitoneum", "Retroperitoneal Space"), ("left atrium", "Heart Atria"), ("small bowel", "Intestine, Small"),
    ("left upper lobe", "Lung"), ("pituitary", "Pituitary Gland"), ("right ventricle", "Heart Ventricles"),
    ("pituitary gland", "Pituitary Gland"),
    # v14: sites left unlinked in the full run
    ("inguinal region", "Groin"), ("left inguinal", "Groin"), ("right lateral ventricle", "Lateral Ventricles"),
    ("temporal region", "Temporal Lobe"), ("left temporal", "Temporal Lobe"), ("posterior fossa", "Cranial Fossa, Posterior"),
    ("gluteal region", "Buttocks"), ("leptomeninges", "Meninges"), ("intracranial", "Brain"),
    ("submandibular", "Submandibular Gland"), ("submandibular gland", "Submandibular Gland"),
])
def test_site_linking(vocab, text, name):
    linker = M.make_linkers(vocab)[1]
    hit = linker.link(text)
    assert (hit["name"] if hit else None) == name


def test_abbreviation_expansion_for_linking(vocab):
    from pathographrag.diagnosis import content_tokens, expand_abbreviations
    linker = M.MeshLinker(vocab.entries(M.DISEASE_BRANCHES, True), vocab.name, kind="diagnosis")
    assert linker.link(expand_abbreviations("GIST"))["ui"] == "D046152"
    assert expand_abbreviations("clear cell RCC") == "clear cell renal cell carcinoma"
    assert expand_abbreviations("GCT of the ovary", {"GCT": "granulosa cell tumour"}) == "granulosa cell tumour of the ovary"
    assert expand_abbreviations("a ten year history") == "a ten year history"      # lower-case words stay
    assert content_tokens("NOS") == []                                                # never a diagnosis part


def test_digit_guard_and_diagnosis_parts(vocab):
    assert M.MeshLinker._adds_words("chromosome 9 trisomy", "duplication chromosome 16".split())
    assert not M.MeshLinker._adds_words("chromosome 16 trisomy", "trisomy chromosome 16".split())
    dx = M.make_linkers(vocab)[0]
    parts = M.link_diagnosis(dx, "solitary fibrous tumour, WHO grade I")
    assert [(t, h["ui"] if h else None) for t, h in parts] == [("solitary fibrous tumour, WHO grade I", "D054364")]
    parts = M.link_diagnosis(dx, "GIST and hepatocellular carcinoma")
    assert {h["ui"] for _, h in parts if h} == {"D046152", "D006528"}


def test_fuzzy_counts_unknown_trigrams(vocab):
    linker = M.MeshLinker(vocab.entries(M.ANATOMY_BRANCHES, False), vocab.name, kind="organ")
    assert linker._fuzzy("lobe lung") is None            # 'lobe' is not in this vocabulary: no free match


def test_consolidate_markers_and_findings():
    rows = pd.DataFrame({"case_id": ["C1"] * 5, "marker": ["CD34", "CD34", "S100", "EMA", "Ki-67"],
                         "marker_type": ["ihc"] * 5, "result": ["positive", "negative", "negative", "not_stated",
                                                                 "equivocal"],
                         "source": ["caption", "case_text", "case_text", "caption", "caption"]})
    g = consolidate_markers(rows).set_index("marker")
    assert g.loc["CD34", "result"] == "conflicting" and g.loc["S100", "result"] == "negative"
    assert g.loc["EMA", "result"] == "tested" and g.loc["Ki-67", "result"] == "equivocal"
    assert list(g.loc["CD34", "sources"]) == ["caption", "case_text"]
    assert finding_key("Spindle cells in fascicles") == "spindle cell in fascicle" and finding_key("") is None


# ---------------------------------------------------------------------------
# Fake Neo4j: enough Cypher to test the loader (nodes, vectors, edges, counts, the validation queries)
# ---------------------------------------------------------------------------
class _Rec(dict):
    def data(self):
        return dict(self)


class _Res:
    def __init__(self, records):
        self.records = [_Rec(r) for r in records]

    def consume(self):
        return None


class FakeNeo4j:
    def __init__(self, with_vector_proc=True):
        self.nodes, self.edges, self.queries = {}, [], []
        self.with_vector_proc = with_vector_proc

    def session(self, database=None):
        fake = self

        class S:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def run(self, q):
                fake.queries.append(q)
                if "DETACH DELETE" in q:
                    fake.nodes, fake.edges = {}, []
                return _Res([])
        return S()

    def execute_query(self, q, params=None, database_=None):
        self.queries.append(q)
        params = params or {}
        m = re.search(r"MERGE \(n:(\w+) \{(\w+): row\.k\}\) SET n \+= row\.p", q)
        if m:
            for r in params["rows"]:
                self.nodes.setdefault(m.group(1), {}).setdefault(r["k"], {}).update(
                    {k: v for k, v in r["p"].items() if v is not None})
            return _Res([])
        m = re.search(r"MATCH \(n:(\w+) \{\w+: row\.k\}\) (?:CALL db\.create\.setNodeVectorProperty\(n, '(\w+)'|SET n\.(\w+))", q)
        if m:
            if "setNodeVectorProperty" in q and not self.with_vector_proc:
                raise RuntimeError("There is no procedure with the name `db.create.setNodeVectorProperty`")
            prop = m.group(2) or m.group(3)
            for r in params["rows"]:
                if r["k"] in self.nodes.get(m.group(1), {}):
                    self.nodes[m.group(1)][r["k"]][prop] = np.asarray(r["v"], np.float32)
            return _Res([{"n": len(params["rows"])}])
        m = re.search(r"MATCH \(a:(\w+) \{\w+: row\.s\}\) MATCH \(b:(\w+) \{\w+: row\.d\}\) CREATE \(a\)-\[r:(\w+)\]", q)
        if m:
            la, lb, t = m.groups()
            for r in params["rows"]:
                if r["s"] in self.nodes.get(la, {}) and r["d"] in self.nodes.get(lb, {}):
                    self.edges.append((la, r["s"], t, lb, r["d"], r["p"]))
            return _Res([])
        m = re.search(r"^MATCH \(n:(\w+)\) RETURN count\(n\) AS n$", q)
        if m:
            return _Res([{"n": len(self.nodes.get(m.group(1), {}))}])
        m = re.search(r"^MATCH \(\)-\[r:(\w+)\]->\(\) RETURN count\(r\) AS n$", q)
        if m:
            return _Res([{"n": sum(e[2] == m.group(1) for e in self.edges)}])
        if "WHERE NOT EXISTS { MATCH (:Case)-[:HAS_IMAGE]->(i) }" in q:
            have = {e[4] for e in self.edges if e[2] == "HAS_IMAGE"}
            return _Res([{"n": len(set(self.nodes.get("Image", {})) - have)}])
        if "c.split <> 'graph'" in q:
            return _Res([{"n": sum(v.get("split") != "graph" for v in self.nodes.get("Case", {}).values())}])
        if "{marker: $a}" in q:
            def has(case, t, mk):
                imgs = {e[4] for e in self.edges if e[2] == "HAS_IMAGE" and e[1] == case}
                return any(e[2] == t and e[4] == mk and (e[1] == case or e[1] in imgs) for e in self.edges)
            n = sum(has(c, "POSITIVE_FOR", params["a"]) and has(c, "NEGATIVE_FOR", params["b"])
                    for c in self.nodes.get("Case", {}))
            return _Res([{"n": n}])
        if "db.index.vector.queryNodes" in q:
            items = [(k, v["embedding"]) for k, v in self.nodes.get("Image", {}).items() if "embedding" in v]
            v = np.asarray(params["v"], np.float32)
            items.sort(key=lambda kv: -float(kv[1] @ v))
            return _Res([{"key": k, "score": 1.0} for k, _ in items[:params["k"]]])
        if "RETURN count(" in q and " AS n" in q:
            return _Res([{"n": 0}])
        if "dbms.components" in q:
            return _Res([{"v": "5.26.0-fake"}])
        return _Res([])


def test_clean_values():
    assert clean(np.int64(3)) == 3 and clean(np.float32(1.5)) == 1.5 and clean(float("nan")) is None
    assert clean(pd.NA) is None and clean(np.array(["a", None, "b"], dtype=object)) == ["a", "b"]
    assert clean([1, "x"]) == ["1", "x"] and clean(np.bool_(True)) is True


# ---------------------------------------------------------------------------
# Steps 1-8 end to end on the fixture release
# ---------------------------------------------------------------------------
def _chain(tmp_path, extra_text=None, captions=None, move=None):
    """Steps 1-7 on the fixture. extra_text: case_id -> text appended to the case; captions: file -> new
    caption; move: case_id -> split (the case and its images), applied after the default moves."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from fixture import build_fixture
    from pathographrag import ingest
    from test_extract import FakeVLLM
    from test_ingest import fake_scores
    release = build_fixture(tmp_path / "mc")
    t = pq.read_table(release / "cases.parquet").to_pylist()
    for row in t:
        for c in row["cases"]:
            if c["case_id"] == "PMC100001_01":
                c["case_text"] += (" Tumour cells were positive for CD34 and negative for S100 and STAT6 (Figure 1)."
                                   " The final diagnosis was solitary fibrous tumour.")
            c["case_text"] += (extra_text or {}).get(c["case_id"], "")
    pq.write_table(pa.table({"article_id": [r["article_id"] for r in t], "cases": pa.array([r["cases"] for r in t])}),
                   release / "cases.parquet")
    if captions:
        cl = pd.read_csv(release / "captions_and_labels.csv")
        cl["caption"] = [captions.get(f, c) for f, c in zip(cl["file"], cl["caption"])]
        cl.to_csv(release / "captions_and_labels.csv", index=False)
    sel, split, text, ext, enc, gdir = (tmp_path / x for x in ("sel", "split", "text", "ext", "enc", "graph"))
    ingest.write_outputs(ingest.select_pathology(release, image_scores=fake_scores()), sel)
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True)  # noqa: E731
    p = run(ROOT / "scripts/02_split.py", "--selection-dir", sel, "--multicare-dir", release, "--out-dir", split,
            "--test-from-year", "2021")
    assert p.returncode == 0, p.stderr
    # the fixture is tiny: put PMC100001 (the case with text, markers and a diagnosis) in the graph split
    for name, key in (("case_split", "case_id"), ("image_split", "file")):
        df = pd.read_parquet(split / f"{name}.parquet")
        df.loc[df[key].astype(str).str.startswith("PMC100001"), "split"] = "graph"
        if move:
            sel_img = pd.read_parquet(sel / "pathology_images.parquet")
            ids = df[key] if key == "case_id" else df[key].map(dict(zip(sel_img["file"], sel_img["case_id"])))
            df.loc[ids.isin(set(move)), "split"] = ids.map(move)
        df.to_parquet(split / f"{name}.parquet", index=False)
    p = run(ROOT / "scripts/04_prepare_text.py", "--selection-dir", sel, "--split-dir", split, "--out-dir", text)
    assert p.returncode == 0, p.stderr
    server = FakeVLLM("response_format")
    try:
        p = run(ROOT / "scripts/05_extract.py", "--selection-dir", sel, "--text-dir", text, "--split-dir", split,
                "--out-dir", ext, "--base-url", server.url, "--model", "fake", "--concurrency", "4")
    finally:
        server.close()
    assert p.returncode == 0, p.stderr
    p = run(ROOT / "scripts/06_encode.py", "--selection-dir", sel, "--text-dir", text, "--split-dir", split,
            "--multicare-dir", release, "--out-dir", enc, "--image-model", "toy", "--text-model", "toy",
            "--device", "cpu", "--n-jobs", "0")
    assert p.returncode == 0, p.stderr
    p = run(ROOT / "scripts/07_build_graph.py", "--selection-dir", sel, "--text-dir", text, "--split-dir", split,
            "--extract-dir", ext, "--encode-dir", enc, "--image-model", "toy", "--text-model", "toy",
            "--alt-encode", f"toy={enc}",
            "--mesh-desc", DATA / "mesh_desc_sample.xml.gz", "--mesh-supp", DATA / "mesh_supp_sample.xml.gz",
            "--out-dir", gdir)
    assert p.returncode == 0, p.stderr
    return gdir, split


def test_steps_7_and_8_end_to_end(tmp_path):
    import importlib.util
    gdir, split = _chain(tmp_path)
    g = read_graph(gdir)
    N, E = g["nodes"], g["edges"]
    graph_cases = set(pd.read_parquet(split / "case_split.parquet").query("split == 'graph'")["case_id"])
    assert set(N["Case"]["case_id"]) == graph_cases and (N["Case"]["split"] == "graph").all()
    assert set(N["Image"]["case_id"]) <= graph_cases
    dx = E["DIAGNOSED_WITH"].set_index("src")
    assert dx.loc["PMC100001_01", "dst"] == "D054364" and dx.loc["PMC100001_01", "link_method"] == "exact"
    assert set(E["IS_A"].query("label == 'Diagnosis'")["src"]) >= {"D054364"}
    assert {"D054364", "D009370", "D009369"} <= set(N["Diagnosis"]["diagnosis"])          # ancestors added
    pos = E["POSITIVE_FOR"]
    assert ("Case", "PMC100001_01", "CD34") in set(zip(pos["src_label"], pos["src"], pos["dst"]))
    prof = E["MARKER_PROFILE"].set_index(["src", "dst"])
    assert prof.loc[("D054364", "CD34"), "n_pos"] == 1 and prof.loc[("D054364", "S100"), "n_neg"] == 1
    assert len(E["HAS_CHUNK"]) == len(N["Chunk"]) and (N["Chunk"]["emb_row"] >= 0).all()
    assert (N["Image"]["emb_row"] >= 0).all() and "emb_row_toy" in N["Image"]
    assert E["HAS_FINDING"]["dst"].str.contains("spindle").any()
    assert len(E["STAINED_WITH"]) and set(E["STAINED_WITH"]["dst"]) <= set(N["Stain"]["stain"])
    rep = (gdir / "graph_report.md").read_text()
    for h in ("## Nodes and edges", "## Integrity", "## Diagnosis linking (MeSH)", "## Marker profiles",
              "Dev or test items in the graph: 0 cases, 0 images"):
        assert h in rep, h

    # step 8 against the fake database
    spec = importlib.util.spec_from_file_location("load08", ROOT / "scripts/08_load_neo4j.py")
    load08 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(load08)
    meta = json.loads((gdir / "graph_meta.json").read_text())
    vectors = load08.gather_vectors(g, meta)
    assert {("Image", "embedding"), ("Image", "caption_embedding"), ("Image", "embedding_toy"),
            ("Chunk", "embedding")} <= set(vectors)
    case_markers = pd.read_parquet(gdir / "case_marker_summary.parquet")
    for proc in (True, False):
        fake = FakeNeo4j(with_vector_proc=proc)
        loader = Neo4jLoader(fake, batch=3, log=lambda *a: None)
        load_graph(loader, g, vectors)
        checks = "\n".join(validate(loader, g, vectors, case_markers, n_probe=3, k=2))
        assert "All checks passed." in checks, checks
        assert "MISMATCH" not in checks and "'CD34 positive and S100 negative': 1 cases (tables: 1)" in checks
        assert any("CREATE VECTOR INDEX image_embedding" in q for q in fake.queries)
        assert any("CREATE FULLTEXT INDEX chunk_text" in q for q in fake.queries)
        with_vec = int(np.any(vectors[("Image", "embedding")][1], axis=1).sum())   # zero vectors are skipped
        assert with_vec > 0 and sum("embedding" in v for v in fake.nodes["Image"].values()) == with_vec
    # the script's dry run needs no database
    p = subprocess.run([sys.executable, ROOT / "scripts/08_load_neo4j.py", "--graph-dir", gdir, "--dry-run"],
                       capture_output=True, text=True)
    assert p.returncode == 0 and "Vectors:" in p.stdout, p.stderr
