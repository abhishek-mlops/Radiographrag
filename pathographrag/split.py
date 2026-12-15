"""Step 2: split articles into graph / dev / test without leakage.

The unit of the split is a group of articles: one article with all its cases and
images, merged with any other article that shares a duplicate image or an
identical case text (reused figures, duplicate publications). A test case can
therefore never retrieve its own image or narrative from the graph.

Test takes the most recent articles, so an LLM whose training data ends before
those years is unlikely to have seen them. Dev is a random sample of the rest.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("graph", "dev", "test")


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------
def file_md5(path: Path) -> str | None:
    try:
        return hashlib.md5(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def dhash(path: Path, size: int = 8) -> int | None:
    """64-bit difference hash: robust to resizing and re-encoding, not to cropping.

    Flat images have uninformative hashes (often all zero) and must not confirm
    embedding neighbours as duplicate evidence.
    """
    try:
        from PIL import Image
        with Image.open(path) as im:
            gray = im.convert("L")
            sample = np.asarray(gray.resize((32, 32), Image.BILINEAR), dtype=np.int16)
            if int(sample.max()) - int(sample.min()) <= 1:
                return None
            g = np.asarray(gray.resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    except Exception:
        return None
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def embedding_pairs(emb: np.ndarray, groups: np.ndarray, threshold: float, chunk: int = 2048, top_k: int = 20):
    """Index pairs (i < j) in different groups with cosine similarity >= threshold.

    At most top_k neighbours per image are kept, so a cluster of look-alike images
    cannot explode into millions of pairs. Also returns, for every row, its best
    cosine to any image of another group, which the report uses.
    """
    e = emb.astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    n = len(e)
    best = np.full(n, -1.0, dtype=np.float32)
    pairs = []
    for s in range(0, n, chunk):
        sims = e[s:s + chunk] @ e.T
        same = groups[s:s + chunk, None] == groups[None, :]
        sims[same] = -1.0
        best[s:s + chunk] = sims.max(axis=1) if n > 1 else -1.0
        hit_rows = np.nonzero((sims >= threshold).any(axis=1))[0]
        for r in hit_rows:
            cols = np.nonzero(sims[r] >= threshold)[0]
            if len(cols) > top_k:
                cols = cols[np.argsort(-sims[r, cols])[:top_k]]
            i = s + int(r)
            for c in cols:
                a, b = (i, int(c)) if i < c else (int(c), i)
                pairs.append((a, b, float(sims[r, c])))
    pairs = sorted({(a, b): v for a, b, v in pairs}.items())
    pairs = [(a, b, v) for (a, b), v in pairs]
    return pairs, best


def normalized_text_hash(text: str, min_chars: int = 200) -> str | None:
    t = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    if len(t) < min_chars:
        return None
    return hashlib.md5(t.encode("utf-8")).hexdigest()


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def find_duplicates(images: pd.DataFrame, cases: pd.DataFrame, root: Path,
                    embeddings: np.ndarray | None, emb_threshold: float = 0.97, max_hamming: int = 10) -> dict:
    """Cross-article duplicate evidence.

    images needs columns file, relpath, pmcid; embeddings (optional) rows align with images.
    Returns a dict with a pairs DataFrame (one row per image pair considered), confirmed
    article links, and similarity stats.
    """
    root = Path(root)
    pm = images["pmcid"].to_numpy()
    rows = []

    # 1. byte-identical files in different articles
    md5 = images["relpath"].map(lambda r: file_md5(root / r))
    by_hash: dict[str, list[int]] = {}
    for i, h in enumerate(md5):
        if h:
            by_hash.setdefault(h, []).append(i)
    for idx in by_hash.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if pm[i] != pm[j]:
                    rows.append({"i": i, "j": j, "cosine": 1.0, "hamming": 0, "evidence": "identical_file"})

    # 2. near-duplicates: embedding neighbours confirmed by a pixel hash
    sim_stats = None
    if embeddings is not None and len(images) > 1:
        embedding_indices = np.flatnonzero(np.linalg.norm(embeddings, axis=1) > 1e-12)
        if len(embedding_indices) > 1:
            art_codes = pd.factorize(pm[embedding_indices])[0]
            local_pairs, best = embedding_pairs(embeddings[embedding_indices], art_codes, emb_threshold)
            pairs = [(int(embedding_indices[i]), int(embedding_indices[j]), cos) for i, j, cos in local_pairs]
            q = np.quantile(best, [0.5, 0.9, 0.99, 0.999])
            sim_stats = {
                "threshold": emb_threshold, "max_hamming": max_hamming,
                "embedded_images": int(len(embedding_indices)),
                "best_cross_article_cosine_quantiles": {"50%": float(q[0]), "90%": float(q[1]),
                                                        "99%": float(q[2]), "99.9%": float(q[3])},
                "images_with_a_neighbour_above_threshold": int((best >= emb_threshold).sum()),
            }
        else:
            pairs = []
        if len(embedding_indices) > 1:
            seen = {(r["i"], r["j"]) for r in rows}
            hashes: dict[int, int | None] = {}
            for i, j, cos in pairs:
                if (i, j) in seen:
                    continue
                for k in (i, j):
                    if k not in hashes:
                        hashes[k] = dhash(root / images["relpath"].iat[k])
                hd = hamming(hashes[i], hashes[j]) if hashes[i] is not None and hashes[j] is not None else None
                ok = hd is not None and hd <= max_hamming
                rows.append({"i": i, "j": j, "cosine": round(cos, 4), "hamming": hd,
                             "evidence": "near_duplicate" if ok else "similar_not_confirmed"})

    pairs_df = pd.DataFrame(rows, columns=["i", "j", "cosine", "hamming", "evidence"])
    if len(pairs_df):
        pairs_df["file_a"] = images["file"].to_numpy()[pairs_df["i"]]
        pairs_df["file_b"] = images["file"].to_numpy()[pairs_df["j"]]
        pairs_df["pmcid_a"] = pm[pairs_df["i"]]
        pairs_df["pmcid_b"] = pm[pairs_df["j"]]
        pairs_df["relpath_a"] = images["relpath"].to_numpy()[pairs_df["i"]]
        pairs_df["relpath_b"] = images["relpath"].to_numpy()[pairs_df["j"]]
    links = [(a, b, e) for a, b, e in zip(pairs_df.get("pmcid_a", []), pairs_df.get("pmcid_b", []),
                                          pairs_df.get("evidence", [])) if e in ("identical_file", "near_duplicate")]

    # 3. identical case narratives in different articles
    th = cases.assign(h=cases["case_text"].map(normalized_text_hash)).dropna(subset=["h"])
    text_links = []
    for _, g in th.groupby("h"):
        arts = sorted(set(g["pmcid"]))
        text_links += [(arts[0], b, "identical_case_text") for b in arts[1:]]

    return {"pairs": pairs_df, "links": links + text_links, "similarity": sim_stats}


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
@dataclass
class SplitResult:
    articles: pd.DataFrame          # pmcid, year, group_id, split, n_cases, n_images
    groups: pd.DataFrame            # group_id, year, n_articles, split
    stats: dict = field(default_factory=dict)


def build_groups(articles: pd.DataFrame, links) -> pd.DataFrame:
    uf = UnionFind(articles["pmcid"].tolist())
    for a, b, _ in links:
        if a in uf.parent and b in uf.parent:
            uf.union(a, b)
    out = articles.copy()
    out["group_id"] = out["pmcid"].map(uf.find)
    return out


def assign_splits(articles: pd.DataFrame, test_from_year="auto", test_frac: float = 0.10,
                  dev_frac: float = 0.10, seed: int = 13) -> SplitResult:
    """Split articles; dev_frac is a share of the articles left after the test split."""
    if not 0 < test_frac < 1 or not 0 <= dev_frac < 1 or test_frac + dev_frac >= 1:
        raise ValueError("fractions must satisfy 0 < test, 0 <= dev, test + dev < 1")
    a = articles.copy()
    g = (a.groupby("group_id")
         .agg(year=("year", "max"), n_articles=("pmcid", "size"), n_cases=("n_cases", "sum"),
              n_images=("n_images", "sum"))
         .reset_index())
    total = int(g["n_articles"].sum())
    rng = random.Random(seed)
    g["split"] = "graph"
    dated = g[g["year"].notna()].copy()

    # ---- test: most recent articles
    if test_from_year == "auto":
        target = test_frac * total
        by_year = dated.groupby("year")["n_articles"].sum().sort_index(ascending=False)
        cum, boundary = 0, None
        for y, n in by_year.items():
            if cum + n >= target:
                boundary = int(y)
                break
            cum += n
        if boundary is None:  # fewer dated articles than the target
            boundary = int(dated["year"].min()) if len(dated) else None
        test_ids = list(dated.loc[dated["year"] > boundary, "group_id"]) if boundary is not None else []
        need = target - dated.loc[dated["year"] > boundary, "n_articles"].sum() if boundary is not None else 0
        pool = sorted(dated.loc[dated["year"] == boundary, "group_id"]) if boundary is not None else []
        rng.shuffle(pool)
        sizes = dated.set_index("group_id")["n_articles"]
        taken = 0
        for gid in pool:
            if taken >= need:
                break
            test_ids.append(gid)
            taken += int(sizes[gid])
        rule = (f"all articles from {boundary + 1} onwards plus a random share of {boundary} "
                f"(test articles are all published in {boundary} or later)") if boundary is not None else "none"
        test_year = boundary
    else:
        test_year = int(test_from_year)
        test_ids = list(dated.loc[dated["year"] >= test_year, "group_id"])
        rule = f"all articles published in {test_year} or later"
    g.loc[g["group_id"].isin(set(test_ids)), "split"] = "test"

    # ---- dev: random groups from the rest
    rest = sorted(g.loc[g["split"] == "graph", "group_id"])
    rng.shuffle(rest)
    sizes = g.set_index("group_id")["n_articles"]
    remaining = int(g.loc[g["split"] == "graph", "n_articles"].sum())
    dev_target, taken, dev_ids = dev_frac * remaining, 0, []
    for gid in rest:
        if taken >= dev_target:
            break
        dev_ids.append(gid)
        taken += int(sizes[gid])
    g.loc[g["group_id"].isin(set(dev_ids)), "split"] = "dev"

    a["split"] = a["group_id"].map(g.set_index("group_id")["split"])
    stats = {
        "seed": seed, "test_frac_target": test_frac, "dev_frac_target": dev_frac,
        "dev_articles_target": dev_target, "articles_remaining_before_dev": remaining,
        "test_rule": rule, "test_from_year": test_year,
        "articles": total, "groups": int(len(g)),
        "multi_article_groups": int((g["n_articles"] > 1).sum()),
        "articles_in_multi_article_groups": int(g.loc[g["n_articles"] > 1, "n_articles"].sum()),
        "articles_without_year": int(a["year"].isna().sum()),
    }
    return SplitResult(articles=a, groups=g, stats=stats)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def year_table(articles: pd.DataFrame) -> pd.DataFrame:
    """Articles per year with the share published in that year or later."""
    t = articles.dropna(subset=["year"]).groupby("year").size().rename("articles").sort_index()
    out = t.to_frame()
    out["share_this_year_or_later"] = t[::-1].cumsum()[::-1] / t.sum()
    return out.reset_index()


def split_summary(images: pd.DataFrame, cases: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SPLITS:
        im, ca, ar = images[images["split"] == s], cases[cases["split"] == s], articles[articles["split"] == s]
        yrs = ar["year"].dropna()
        rows.append({
            "split": s, "articles": len(ar), "cases": len(ca), "images": len(im),
            "radiology_candidates": int(im["is_radiology_candidate"].fillna(False).sum())
            if "is_radiology_candidate" in im else (
                int(im["image_kind"].eq("radiology").sum()) if "image_kind" in im else None
            ),
            "year_min": int(yrs.min()) if len(yrs) else None, "year_max": int(yrs.max()) if len(yrs) else None,
            "cases_with_radiology": int(ca["has_radiology_images"].sum()) if "has_radiology_images" in ca else None,
        })
    return pd.DataFrame(rows)


def share_table(images: pd.DataFrame, column: str, top: int = 10) -> pd.DataFrame:
    """Share of each value of `column` within each split (top values overall)."""
    vals = images[column].astype(str).value_counts().head(top).index
    tab = pd.crosstab(images[column].astype(str), images["split"], normalize="columns")
    tab = tab.reindex(index=vals, columns=list(SPLITS), fill_value=0.0)
    return (100 * tab).round(1)


def manifest(params: dict, inputs: dict[str, Path]) -> dict:
    def md5_of(p: Path):
        p = Path(p)
        return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() and p.is_file() else None
    return {"params": params, "inputs": {k: {"path": str(v), "md5": md5_of(v)} for k, v in inputs.items()}}


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
