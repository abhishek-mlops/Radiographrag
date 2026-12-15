import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pathographrag import split as SP  # noqa: E402

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

LONG_TEXT = ("A 54-year-old woman presented with a slowly growing mass of the left thigh. Biopsy showed a spindle cell "
             "neoplasm with storiform architecture; tumour cells were positive for CD34 and negative for S100. ")


def _save(arr, path, size=None, quality=90):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr)
    if size:
        im = im.resize((size, size), Image.BILINEAR)
    im.save(path, format="WEBP", quality=quality)


def build_selection(tmp: Path, n_articles: int = 80, seed: int = 0):
    """Synthetic step-1 outputs with known duplicates. Returns (selection_dir, multicare_dir, scores_path)."""
    rng = np.random.default_rng(seed)
    mc, sel = tmp / "mc", tmp / "sel"
    sel.mkdir(parents=True)
    years = [2010 + (i * 16) // n_articles for i in range(n_articles)]      # 2010 .. 2025, recent years thinner
    arts, cases, images, embs = [], [], [], []
    base = {}
    for i in range(n_articles):
        pmcid = f"PMC{1000 + i}"
        arts.append({"pmcid": pmcid, "year": years[i]})
        cid = f"{pmcid}_01"
        cases.append({"case_id": cid, "pmcid": pmcid, "case_text": f"Case {i}. " + "x" * 50,
                      "has_radiology_images": bool(i % 3 == 0)})
        for k in range(2):
            f = f"{pmcid}_f{k}_A_1_2.webp"
            arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            base[f] = arr
            _save(arr, mc / f"{f[:4]}/{f[:5]}/{f}")
            images.append({"file": f, "relpath": f"{f[:4]}/{f[:5]}/{f}", "case_id": cid, "pmcid": pmcid,
                           "image_kind": "micrograph" if k == 0 else "gross", "stain_primary": "h&e",
                           "tier": "A_agree"})
            v = rng.normal(size=32)
            embs.append(v / np.linalg.norm(v))
    df_img = pd.DataFrame(images)
    E = np.array(embs, dtype=np.float32)
    idx = {f: n for n, f in enumerate(df_img["file"])}
    newest, oldest = f"PMC{1000 + n_articles - 1}", "PMC1005"

    # 1. identical file: the newest article reuses a figure of an old one
    src = f"{oldest}_f0_A_1_2.webp"
    dst = f"{newest}_f1_A_1_2.webp"
    (mc / df_img.loc[idx[dst], "relpath"]).write_bytes((mc / df_img.loc[idx[src], "relpath"]).read_bytes())
    E[idx[dst]] = E[idx[src]]
    # 2. near-duplicate: re-saved larger and at another quality, embedding almost equal
    a, b = "PMC1010_f0_A_1_2.webp", "PMC1020_f0_A_1_2.webp"
    _save(base[a], mc / df_img.loc[idx[b], "relpath"], size=96, quality=60)
    E[idx[b]] = E[idx[a]] + 0.01 * rng.normal(size=32)
    # 3. look-alike for the model but different pixels: not confirmed
    c, d = "PMC1030_f0_A_1_2.webp", "PMC1040_f0_A_1_2.webp"
    E[idx[d]] = E[idx[c]] + 0.01 * rng.normal(size=32)
    # 4. identical case text in two articles
    df_cases = pd.DataFrame(cases)
    df_cases.loc[df_cases["pmcid"] == "PMC1050", "case_text"] = LONG_TEXT
    df_cases.loc[df_cases["pmcid"] == "PMC1060", "case_text"] = LONG_TEXT

    df_img.to_parquet(sel / "pathology_images.parquet", index=False)
    df_cases.to_parquet(sel / "pathology_cases.parquet", index=False)
    pd.DataFrame(arts).to_parquet(sel / "pathology_articles.parquet", index=False)
    (sel / "stats.json").write_text(json.dumps({}))
    scores = tmp / "scores" / "image_scores.parquet"
    scores.parent.mkdir()
    df_img[["file"]].assign(image_kind=df_img["image_kind"]).to_parquet(scores, index=False)
    np.save(scores.with_name("image_scores_embeddings.npy"), E.astype(np.float16))
    return sel, mc, scores, {"newest": newest, "oldest": oldest}


def run_split(sel, mc, scores, out, *extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "02_split.py"), "--selection-dir", str(sel),
                           "--multicare-dir", str(mc), "--image-scores", str(scores), "--out-dir", str(out), *extra],
                          capture_output=True, text=True)


def test_dhash_survives_resaving(tmp_path):
    arr = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    _save(arr, tmp_path / "a.webp")
    _save(arr, tmp_path / "b.webp", size=96, quality=50)
    _save(np.random.default_rng(2).integers(0, 255, (64, 64, 3), dtype=np.uint8), tmp_path / "c.webp")
    ha, hb, hc = (SP.dhash(tmp_path / f"{x}.webp") for x in "abc")
    assert SP.hamming(ha, hb) <= 10 < SP.hamming(ha, hc)
    assert SP.dhash(tmp_path / "missing.webp") is None


def test_dhash_does_not_confirm_flat_images(tmp_path):
    flat = np.full((64, 64, 3), 255, dtype=np.uint8)
    _save(flat, tmp_path / "flat.webp")
    assert SP.dhash(tmp_path / "flat.webp") is None


def test_embedding_pairs_skip_same_group():
    e = np.eye(4, dtype=np.float32)
    e[1] = e[0]
    e[3] = e[2]
    pairs, best = SP.embedding_pairs(e, np.array([0, 1, 2, 2]), 0.99)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]      # 2 and 3 share a group
    assert best[0] == pytest.approx(1.0) and best[2] == pytest.approx(0.0)


def test_find_duplicates_ignores_zero_embedding_rows(tmp_path):
    arr = np.random.default_rng(4).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    _save(arr, tmp_path / "a.webp")
    _save(arr, tmp_path / "b.webp", size=96, quality=50)
    images = pd.DataFrame([
        {"file": "a", "relpath": "a.webp", "pmcid": "PMC1"},
        {"file": "missing", "relpath": "missing.webp", "pmcid": "PMC2"},
        {"file": "b", "relpath": "b.webp", "pmcid": "PMC3"},
    ])
    cases = pd.DataFrame(columns=["case_id", "pmcid", "case_text"])
    embeddings = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32)

    result = SP.find_duplicates(images, cases, tmp_path, embeddings, emb_threshold=0.99)

    assert result["pairs"][["file_a", "file_b"]].values.tolist() == [["a", "b"]]
    assert result["similarity"]["embedded_images"] == 2
    assert result["links"] == [("PMC1", "PMC3", "near_duplicate")]


def test_split_end_to_end(tmp_path):
    sel, mc, scores, ids = build_selection(tmp_path)
    out = tmp_path / "split"
    p = run_split(sel, mc, scores, out)
    assert p.returncode == 0, p.stderr
    art = pd.read_parquet(out / "article_split.parquet").set_index("pmcid")
    stats = json.loads((out / "split_stats.json").read_text())

    ev = stats["duplicates"]["pairs_by_evidence"]
    assert ev.get("identical_file") == 1 and ev.get("near_duplicate") == 1 and ev.get("similar_not_confirmed") == 1
    assert stats["duplicates"]["identical_case_text_links"] == 1
    assert stats["duplicates"]["confirmed_pairs_crossing_splits"] == 0
    # grouped articles share a split; the look-alike pair is not grouped
    assert art.loc[ids["newest"], "split"] == art.loc[ids["oldest"], "split"] == "test"
    assert art.loc["PMC1010", "group_id"] == art.loc["PMC1020", "group_id"]
    assert art.loc["PMC1050", "group_id"] == art.loc["PMC1060", "group_id"]
    assert art.loc["PMC1030", "group_id"] != art.loc["PMC1040", "group_id"]
    assert stats["test_articles_older_than_boundary_via_duplicate_groups"] == 1

    shares = art["split"].value_counts(normalize=True)
    assert 0.09 <= shares["test"] <= 0.16 and 0.09 <= shares["dev"] <= 0.13
    test_articles = int((art["split"] == "test").sum())
    assert stats["dev_articles_target"] == pytest.approx((len(art) - test_articles) * 0.10)
    assert int((art["split"] == "dev").sum()) >= stats["dev_articles_target"]
    boundary = stats["test_from_year"]
    test_years = art.loc[(art["split"] == "test") & (art.index != ids["oldest"]), "year"]
    assert (test_years >= boundary).all()
    assert (art.loc[art["split"] != "test", "year"] <= boundary).all()   # nothing newer left out of test

    imgs = pd.read_parquet(out / "image_split.parquet")
    cases = pd.read_parquet(out / "case_split.parquet")
    assert imgs.groupby("pmcid")["split"].nunique().max() == 1
    assert set(cases["split"]) == {"graph", "dev", "test"}
    report = (out / "split_report.md").read_text()
    assert "Test rule" in report and "Articles per year" in report and "Primary stain" in report
    assert (out / "duplicates_review.html").exists() and (out / "split_manifest.json").exists()


def test_split_is_frozen_and_reproducible(tmp_path):
    sel, mc, scores, _ = build_selection(tmp_path)
    out1, out2 = tmp_path / "s1", tmp_path / "s2"
    assert run_split(sel, mc, scores, out1).returncode == 0
    again = run_split(sel, mc, scores, out1)
    assert again.returncode != 0 and "frozen" in (again.stderr + again.stdout)
    assert run_split(sel, mc, scores, out2).returncode == 0
    a = pd.read_parquet(out1 / "article_split.parquet")
    b = pd.read_parquet(out2 / "article_split.parquet")
    pd.testing.assert_frame_equal(a, b)
    assert run_split(sel, mc, scores, out1, "--force", "--seed", "99").returncode == 0


def test_fixed_test_year(tmp_path):
    sel, mc, scores, ids = build_selection(tmp_path)
    out = tmp_path / "split"
    assert run_split(sel, mc, scores, out, "--test-from-year", "2023").returncode == 0
    art = pd.read_parquet(out / "article_split.parquet").set_index("pmcid")
    recent = art[art["year"] >= 2023]
    assert (recent["split"] == "test").all()
    assert set(art.loc[art["split"] == "test"].index) - set(recent.index) == {ids["oldest"]}


def test_assign_splits_validates_fractions():
    a = pd.DataFrame({"pmcid": ["P1"], "year": [2020], "group_id": ["P1"], "n_cases": [1], "n_images": [1]})
    with pytest.raises(ValueError):
        SP.assign_splits(a, test_frac=0.6, dev_frac=0.5)
