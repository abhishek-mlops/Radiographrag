"""In-memory hybrid retrieval over the radiology graph tables."""
from __future__ import annotations

import re
from collections import Counter
from math import log

import numpy as np
import pandas as pd


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "in", "into",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with",
}


def _text(value) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _term_list(value) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", _text(value))
            if len(token) > 1 and not token.isdigit() and token not in _STOP_WORDS]


def _tokens(value) -> set[str]:
    return set(_term_list(value))


class BM25:
    """Okapi BM25 over case documents, counting each query term once."""

    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75):
        self.term_counts = [Counter(_term_list(document)) for document in documents]
        self.lengths = np.asarray([sum(counts.values()) for counts in self.term_counts], dtype=np.float32)
        self.average_length = float(self.lengths.mean()) if len(self.lengths) and self.lengths.mean() else 1.0
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {
            term: log(1.0 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self.k1, self.b, self.n = k1, b, len(documents)

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        terms = _tokens(query)
        for i, counts in enumerate(self.term_counts):
            length_norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average_length)
            for term in terms & counts.keys():
                frequency = counts[term]
                scores[i] += self.idf[term] * frequency * (self.k1 + 1) / (frequency + length_norm)
        return scores


def top_k(scores: np.ndarray, k: int, floor: float = -np.inf) -> tuple[np.ndarray, np.ndarray]:
    indices = np.flatnonzero(scores > floor)
    if k <= 0 or not len(indices):
        return indices[:0], scores[indices[:0]]
    if len(indices) > k:
        indices = indices[np.argpartition(-scores[indices], k - 1)[:k]]
    order = np.lexsort((indices, -scores[indices]))
    indices = indices[order]
    return indices, scores[indices]


def rrf(rankings: dict, k: int = 60, weights: dict | None = None) -> dict:
    scores = {}
    for name, items in rankings.items():
        weight = (weights or {}).get(name, 1.0)
        for rank, item in enumerate(items, 1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return scores


def _unit(vector) -> np.ndarray:
    if vector is None:
        return np.zeros(0, dtype=np.float32)
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else np.zeros_like(vector)


class RadiologyRetriever:
    """Rank graph-split cases using findings, BM25, MedCPT chunks and BiomedCLIP images.

    The caller supplies embeddings from Step 6 and query vectors generated from masked query material.
    Only cases with a source-verified final diagnosis are eligible for ranking.
    """

    def __init__(self, graph: dict, image_embeddings: np.ndarray | None = None,
                 chunk_embeddings: np.ndarray | None = None):
        nodes, edges = graph["nodes"], graph["edges"]
        cases = nodes["Case"]
        eligible = cases["split"].eq("graph") & cases["diagnosis_quote_verified"].fillna(False).astype(bool)
        eligible &= cases["final_diagnosis"].fillna("").astype(str).str.strip().ne("")
        self.cases = cases[eligible].reset_index(drop=True)
        self.ids = self.cases["case_id"].tolist()
        self.index = {case_id: i for i, case_id in enumerate(self.ids)}
        self.n = len(self.ids)

        facts = nodes["RadiologyFact"]
        self.facts = facts[facts["case_id"].isin(self.index) & facts["fact_type"].eq("imaging_finding")].copy()
        self.facts_by_case = {case_id: group for case_id, group in self.facts.groupby("case_id", sort=False)}
        self.images = nodes["Image"]
        self.images = self.images[self.images["case_id"].isin(self.index)].copy()
        self.chunks = nodes["Chunk"]
        self.chunks = self.chunks[self.chunks["case_id"].isin(self.index)].copy()
        self.image_embeddings = np.asarray(image_embeddings) if image_embeddings is not None else None
        self.chunk_embeddings = np.asarray(chunk_embeddings) if chunk_embeddings is not None else None
        self.documents = self._documents()
        self.bm25 = BM25(self.documents)

    def _documents(self) -> list[str]:
        chunks = self.chunks.sort_values(["case_id", "order"]) if "order" in self.chunks else self.chunks
        chunk_text = chunks.groupby("case_id")["text"].apply(" ".join).to_dict()
        caption_text = self.images.groupby("case_id")["caption"].apply(
            lambda values: " ".join(dict.fromkeys(_text(value) for value in values if _text(value)))
        ).to_dict()
        return [f"{chunk_text.get(case_id, '')} {caption_text.get(case_id, '')}".strip() for case_id in self.ids]

    def _structured_scores(self, query_facts: list[dict]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        for case_id, rows in self.facts_by_case.items():
            case_score = 0.0
            for query in query_facts:
                q_text = _tokens(query.get("text"))
                q_anatomy = _tokens(query.get("anatomy"))
                best = 0.0
                for row in rows.itertuples(index=False):
                    score = 0.0
                    for field, weight in (("modality", 2.0), ("laterality", 1.0)):
                        qv, cv = _text(query.get(field)), _text(getattr(row, field))
                        if qv and cv and qv == cv:
                            score += weight
                    q_polarity, c_polarity = _text(query.get("polarity")), _text(row.polarity)
                    if q_polarity and c_polarity:
                        score += 1.0 if q_polarity == c_polarity else -1.0
                    c_anatomy = _tokens(row.anatomy)
                    if q_anatomy and c_anatomy:
                        score += 2.0 * len(q_anatomy & c_anatomy) / len(q_anatomy | c_anatomy)
                    c_text = _tokens(row.text)
                    if q_text and c_text:
                        score += len(q_text & c_text) / len(q_text | c_text)
                    best = max(best, score)
                case_score += best
            scores[self.index[case_id]] = case_score
        return scores

    def _image_scores(self, query_images: list[dict]) -> np.ndarray:
        scores = np.full(self.n, -np.inf, dtype=np.float32)
        if self.image_embeddings is None or not query_images:
            return scores
        images = self.images
        valid = images["emb_row"].ge(0) & images["image_ok"].fillna(False).astype(bool)
        images = images[valid]
        if not len(images):
            return scores
        rows = images["emb_row"].to_numpy(dtype=int)
        matrix = np.asarray(self.image_embeddings[rows], dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
        case_rows = images["case_id"].map(self.index).to_numpy(dtype=int)
        modalities = images["modality"].map(_text).to_numpy()
        for query in query_images:
            vector = _unit(query.get("embedding"))
            if not vector.any():
                continue
            if vector.shape[0] != matrix.shape[1]:
                raise ValueError("query image embedding dimension does not match the image index")
            modality = _text(query.get("modality"))
            selected = np.ones(len(matrix), dtype=bool)
            if modality:
                known = modalities != ""
                selected &= ~known | (modalities == modality)
            if not selected.any():
                continue
            sims = matrix[selected] @ vector
            for case_row, similarity in zip(case_rows[selected], sims):
                scores[case_row] = max(scores[case_row], float(similarity))
        return scores

    def _dense_scores(self, query_vectors: np.ndarray | None) -> np.ndarray:
        scores = np.full(self.n, -np.inf, dtype=np.float32)
        if self.chunk_embeddings is None or query_vectors is None or not len(self.chunks):
            return scores
        chunks = self.chunks[self.chunks["emb_row"].ge(0)]
        if not len(chunks):
            return scores
        q = np.asarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        if q.ndim != 2:
            raise ValueError("query chunk embeddings must be a one- or two-dimensional array")
        if not len(q):
            return scores
        if q.shape[1] != self.chunk_embeddings.shape[1]:
            raise ValueError("query chunk embedding dimension does not match the text index")
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        rows = chunks["emb_row"].to_numpy(dtype=int)
        matrix = np.asarray(self.chunk_embeddings[rows], dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
        case_rows = chunks["case_id"].map(self.index).to_numpy(dtype=int)
        by_case = {}
        for case_row, vector_row in zip(case_rows, matrix):
            by_case.setdefault(case_row, []).append(vector_row)
        for case_row, vectors in by_case.items():
            best_per_query = np.max(q @ np.stack(vectors).T, axis=1)
            scores[case_row] = float(best_per_query.mean())
        return scores

    def search(self, query: dict, query_chunk_vectors: np.ndarray | None = None,
               top_n: int = 10, weights: dict | None = None) -> list[dict]:
        if top_n < 1:
            raise ValueError("top_n must be positive")
        query_facts = query.get("findings") or []
        query_images = query.get("images") or []
        structured = self._structured_scores(query_facts)
        lexical = self.bm25.score(_text(query.get("text")))
        dense = self._dense_scores(query_chunk_vectors)
        image = self._image_scores(query_images)

        rankings = {}
        for name, scores, floor in (
            ("structured", structured, 0.0), ("bm25", lexical, 0.0),
            ("dense", dense, -np.inf), ("image", image, -np.inf),
        ):
            indices, _ = top_k(scores, min(top_n, self.n), floor=floor)
            if len(indices):
                rankings[name] = [self.ids[i] for i in indices]
        fused = rrf(rankings, weights=weights)
        ordered = sorted(fused, key=lambda case_id: (-fused[case_id], case_id))[:top_n]
        sources = {case_id: [name for name, ids in rankings.items() if case_id in ids] for case_id in ordered}
        case_records = self.cases.set_index("case_id")
        results = []
        for case_id in ordered:
            matched_facts = self.facts_by_case.get(case_id)
            evidence = []
            if matched_facts is not None:
                for row in matched_facts.itertuples(index=False):
                    evidence.append({
                        "finding": row.text, "modality": row.modality, "anatomy": row.anatomy,
                        "laterality": row.laterality, "polarity": row.polarity,
                        "quote": row.quote, "evidence_id": row.evidence_id,
                    })
            results.append({
                "case_id": case_id, "final_diagnosis": case_records.at[case_id, "final_diagnosis"],
                "score": fused[case_id], "retrievers": sources[case_id], "findings": evidence,
            })
        return results
