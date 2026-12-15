"""Step 8: load the step 7 tables into Neo4j, add vector and full-text indexes, and check the result.

The database is rebuilt from the tables on every run (reset, then load), so the tables stay the single
source of truth. Vectors are stored with db.create.setNodeVectorProperty (float32) where available.
Indexes:
    image_embedding          Image.embedding           (main image model, e.g. CONCH, cosine)
    image_caption_embedding  Image.caption_embedding   (same model's text encoder, same space)
    image_embedding_<alt>    Image.embedding_<alt>     (e.g. QuiltNet, for the baseline)
    chunk_embedding          Chunk.embedding           (MedCPT, cosine)
    image_caption, chunk_text  full-text indexes on captions and chunk text
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .graph import NODE_KEYS

EDGE_LABELS = {  # type -> (source label, target label); None = per-row column
    "DESCRIBES": ("Article", "Case"), "HAS_IMAGE": ("Case", "Image"), "HAS_CHUNK": ("Case", "Chunk"),
    "REFERENCED_IN": ("Image", "Chunk"), "STAINED_WITH": ("Image", "Stain"), "SHOWS": ("Image", "Finding"),
    "HAS_FINDING": ("Case", "Finding"), "DIAGNOSED_WITH": ("Case", "Diagnosis"), "LOCATED_IN": ("Case", "Organ"),
    "MARKER_PROFILE": ("Diagnosis", "Marker"),
    "HAS_FACT": ("Case", "RadiologyFact"), "SUPPORTED_BY": ("RadiologyFact", "Evidence"),
    "HAS_RADIOLOGY_DIAGNOSIS": ("Case", "RadiologyDiagnosis"),
    "POSITIVE_FOR": ("src_label", "Marker"), "NEGATIVE_FOR": ("src_label", "Marker"),
    "EQUIVOCAL_FOR": ("src_label", "Marker"), "TESTED_FOR": ("src_label", "Marker"),
    "IS_A": ("label", "label"),
}
DROP_EDGE_COLS = {"src", "dst", "src_label", "label", "marker_type"}


def clean(v):
    """A value Neo4j can store: None, bool, int, float, str, or a list of one of those."""
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(float(v)) else float(v)
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple, np.ndarray)):
        items = [x for x in (clean(x) for x in v) if x is not None and not isinstance(x, list)]
        if any(isinstance(x, str) for x in items):
            items = [str(x) for x in items]
        return items
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def node_rows(df: pd.DataFrame, key: str) -> list[dict]:
    props = [c for c in df.columns if c != key]
    return [{"k": clean(row[0]), "p": {c: clean(x) for c, x in zip(props, row[1:])}}
            for row in df[[key, *props]].itertuples(index=False, name=None)]


def edge_rows(df: pd.DataFrame) -> list[dict]:
    props = [c for c in df.columns if c not in DROP_EDGE_COLS]
    return [{"s": clean(s), "d": clean(d), "p": {c: clean(x) for c, x in zip(props, rest)}}
            for s, d, *rest in df[["src", "dst", *props]].itertuples(index=False, name=None)]


class Neo4jLoader:
    def __init__(self, driver, database: str = "neo4j", batch: int = 2000, log=print):
        self.driver, self.db, self.batch, self.log = driver, database, batch, log
        self.vector_proc = True

    # -- plumbing --------------------------------------------------------------------------------------
    def run(self, query: str, **params) -> list[dict]:
        res = self.driver.execute_query(query, params, database_=self.db)
        return [r.data() for r in res.records]

    def run_auto(self, query: str) -> None:
        """Auto-commit transaction (needed for CALL ... IN TRANSACTIONS)."""
        with self.driver.session(database=self.db) as s:
            s.run(query).consume()

    def _batches(self, query: str, rows: list, size: int | None = None, label: str = "") -> int:
        size = size or self.batch
        for i in range(0, len(rows), size):
            self.run(query, rows=rows[i:i + size])
        if label:
            self.log(f"  {label}: {len(rows):,}")
        return len(rows)

    # -- steps -----------------------------------------------------------------------------------------
    def reset(self, index_names) -> None:
        self.run_auto("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS")
        for name in index_names:
            self.run(f"DROP INDEX {name} IF EXISTS")

    def constraints(self) -> None:
        for label, key in NODE_KEYS.items():
            self.run(f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")

    def load_nodes(self, label: str, df: pd.DataFrame) -> int:
        key = NODE_KEYS[label]
        q = f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.k}}) SET n += row.p"
        return self._batches(q, node_rows(df, key), label=f"{label} nodes")

    def set_vectors(self, label: str, keys, vectors: np.ndarray, prop: str) -> int:
        key = NODE_KEYS[label]
        rows = [{"k": clean(k), "v": [float(x) for x in v]} for k, v in zip(keys, vectors) if np.any(v)]
        proc = (f"UNWIND $rows AS row MATCH (n:{label} {{{key}: row.k}}) "
                f"CALL db.create.setNodeVectorProperty(n, '{prop}', row.v) RETURN count(*) AS n")
        plain = f"UNWIND $rows AS row MATCH (n:{label} {{{key}: row.k}}) SET n.{prop} = row.v"
        if self.vector_proc:
            try:
                return self._batches(proc, rows, size=500, label=f"{label}.{prop} vectors")
            except Exception as exc:                          # older server: store as a plain float list
                if "setNodeVectorProperty" not in str(exc) and "procedure" not in str(exc).lower():
                    raise
                self.vector_proc = False
                self.log("  (db.create.setNodeVectorProperty not available; storing vectors as float lists)")
        return self._batches(plain, rows, size=500, label=f"{label}.{prop} vectors")

    def load_edges(self, rtype: str, df: pd.DataFrame) -> int:
        if not len(df):
            return 0
        a_lab, b_lab = EDGE_LABELS[rtype]
        groups = [((a_lab, b_lab), df)]
        if a_lab in df.columns:                               # labels per row (marker edges, IS_A)
            groups = []
            for lab, g in df.groupby(a_lab):
                groups.append(((lab, lab if b_lab == a_lab else b_lab), g))
        n = 0
        for (sa, sb), g in groups:
            q = (f"UNWIND $rows AS row MATCH (a:{sa} {{{NODE_KEYS[sa]}: row.s}}) "
                 f"MATCH (b:{sb} {{{NODE_KEYS[sb]}: row.d}}) CREATE (a)-[r:{rtype}]->(b) SET r += row.p")
            n += self._batches(q, edge_rows(g), label=f"{rtype} ({sa}->{sb})")
        return n

    def vector_index(self, name: str, label: str, prop: str, dims: int) -> None:
        self.run(f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.{prop}) "
                 f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dims)}, `vector.similarity_function`: 'cosine'}}}}")

    def fulltext_index(self, name: str, label: str, prop: str) -> None:
        self.run(f"CREATE FULLTEXT INDEX {name} IF NOT EXISTS FOR (n:{label}) ON EACH [n.{prop}]")

    def await_indexes(self, seconds: int = 1800) -> None:
        self.run(f"CALL db.awaitIndexes({int(seconds)})")

    # -- checks ----------------------------------------------------------------------------------------
    def count_nodes(self, label: str) -> int:
        return int(self.run(f"MATCH (n:{label}) RETURN count(n) AS n")[0]["n"])

    def count_edges(self, rtype: str) -> int:
        return int(self.run(f"MATCH ()-[r:{rtype}]->() RETURN count(r) AS n")[0]["n"])

    def scalar(self, query: str, **params) -> int:
        return int(self.run(query, **params)[0]["n"])

    def vector_neighbours(self, index: str, vector, k: int) -> list:
        rows = self.run(f"CALL db.index.vector.queryNodes('{index}', $k, $v) YIELD node, score "
                        f"RETURN node.file AS key, score", k=int(k), v=[float(x) for x in vector])
        return [r["key"] for r in rows]


def load_graph(loader: Neo4jLoader, graph: dict, vectors: dict, reset: bool = True) -> dict:
    """graph: {"nodes": {label: df}, "edges": {type: df}}; vectors: {(label, prop): (keys, array, index_name)}."""
    index_names = [v[2] for v in vectors.values()] + ["image_caption", "chunk_text"]
    if reset:
        loader.log("Resetting the database ...")
        loader.reset(index_names)
    loader.constraints()
    loaded = {"nodes": {}, "edges": {}}
    for label, df in graph["nodes"].items():
        loaded["nodes"][label] = loader.load_nodes(label, df)
    for (label, prop), (keys, arr, _) in vectors.items():
        loader.set_vectors(label, keys, arr, prop)
    for rtype, df in graph["edges"].items():
        loaded["edges"][rtype] = loader.load_edges(rtype, df)
    loader.log("Creating indexes ...")
    for (label, prop), (_, arr, name) in vectors.items():
        loader.vector_index(name, label, prop, arr.shape[1])
    loader.fulltext_index("image_caption", "Image", "caption")
    loader.fulltext_index("chunk_text", "Chunk", "text")
    loader.await_indexes()
    return loaded


def validate(loader: Neo4jLoader, graph: dict, vectors: dict, case_markers: pd.DataFrame,
             n_probe: int = 5, k: int = 5, seed: int = 0) -> list[str]:
    """Checks written to the load report: counts against the tables, structure rules, index agreement."""
    out, bad = ["## Counts in Neo4j against the tables", "", "| Item | Tables | Neo4j | |", "| --- | ---: | ---: | --- |"], 0
    for label, df in graph["nodes"].items():
        n = loader.count_nodes(label)
        bad += n != len(df)
        out.append(f"| {label} | {len(df):,} | {n:,} | {'ok' if n == len(df) else 'MISMATCH'} |")
    for rtype in sorted({t for t, df in graph["edges"].items()}):
        expected = len(graph["edges"][rtype])
        n = loader.count_edges(rtype) if expected else 0
        bad += n != expected
        out.append(f"| {rtype} | {expected:,} | {n:,} | {'ok' if n == expected else 'MISMATCH'} |")
    out.append("")
    checks = [
        ("Images without a case (must be 0)",
         "MATCH (i:Image) WHERE NOT EXISTS { MATCH (:Case)-[:HAS_IMAGE]->(i) } RETURN count(i) AS n", 0),
        ("Non-gross images without a stain",
         "MATCH (i:Image) WHERE i.image_kind <> 'gross' AND NOT EXISTS { MATCH (i)-[:STAINED_WITH]->(:Stain) } "
         "RETURN count(i) AS n", None),
        ("Images both positive and negative for one marker",
         "MATCH (i:Image)-[:POSITIVE_FOR]->(m:Marker)<-[:NEGATIVE_FOR]-(i) RETURN count(DISTINCT i) AS n", None),
        ("Cases outside the graph split (must be 0)",
         "MATCH (c:Case) WHERE c.split <> 'graph' RETURN count(c) AS n", 0),
    ]
    out += ["## Structure", ""]
    for name, q, must in checks:
        n = loader.scalar(q)
        bad += must is not None and n != must
        out.append(f"- {name}: {n:,}" + ("" if must is None or n == must else "  **FAILED**"))
    # a signed-marker pattern query, against the tables
    cm = case_markers
    pos = set(cm.loc[(cm["marker"] == "CD34") & (cm["n_pos"] > 0), "case_id"])
    neg = set(cm.loc[(cm["marker"] == "S100") & (cm["n_neg"] > 0), "case_id"])
    q = ("MATCH (c:Case) WHERE (EXISTS { MATCH (c)-[:POSITIVE_FOR]->(:Marker {marker: $a}) } OR "
         "EXISTS { MATCH (c)-[:HAS_IMAGE]->(:Image)-[:POSITIVE_FOR]->(:Marker {marker: $a}) }) AND "
         "(EXISTS { MATCH (c)-[:NEGATIVE_FOR]->(:Marker {marker: $b}) } OR "
         "EXISTS { MATCH (c)-[:HAS_IMAGE]->(:Image)-[:NEGATIVE_FOR]->(:Marker {marker: $b}) }) RETURN count(c) AS n")
    n = loader.scalar(q, a="CD34", b="S100")
    bad += n != len(pos & neg)
    out.append(f"- Pattern query 'CD34 positive and S100 negative': {n:,} cases (tables: {len(pos & neg):,})"
               + ("" if n == len(pos & neg) else "  **FAILED**"))
    n = loader.scalar("CALL db.index.fulltext.queryNodes('chunk_text', 'spindle') YIELD node RETURN count(node) AS n")
    out.append(f"- Full-text search 'spindle' in chunks: {n:,} hits")
    out.append("")
    # vector index against exact numpy neighbours
    key = ("Image", "embedding")
    if key in vectors:
        keys, arr, name = vectors[key]
        keys = np.asarray(keys)
        okm = np.any(arr, axis=1)
        rng = np.random.default_rng(seed)
        probes = rng.choice(np.nonzero(okm)[0], size=min(n_probe, int(okm.sum())), replace=False)
        a = arr[okm].astype(np.float32)
        ka = keys[okm]
        agree = []
        for i in probes:
            exact = list(ka[np.argsort(-(a @ arr[i].astype(np.float32)))[:k]])
            got = loader.vector_neighbours(name, arr[i], k)
            agree.append(len(set(exact) & set(got)) / k)
        out += ["## Vector index", "",
                f"- `{name}`: top-{k} neighbours of {len(probes)} random images agree with exact search "
                f"{np.mean(agree):.0%} (approximate index; 80% or more is normal)", ""]
    out.insert(0, f"**{'All checks passed.' if not bad else f'{bad} check(s) FAILED.'}**\n")
    return out
