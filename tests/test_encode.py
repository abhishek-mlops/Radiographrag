import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pathographrag import encoders as E  # noqa: E402


def test_checks_on_synthetic_embeddings():
    rng = np.random.default_rng(0)
    img = E.l2norm(rng.standard_normal((50, 16)))
    txt = E.l2norm(img + 0.05 * rng.standard_normal((50, 16)))
    r = E.cross_modal_recall(img, txt)
    assert r["R@1"] == 1.0 and r["median_rank"] == 1 and abs(r["chance@1"] - 0.02) < 1e-9
    shuffled = E.cross_modal_recall(img, txt[::-1])
    assert shuffled["R@1"] < 0.2

    centres = E.l2norm(rng.standard_normal((3, 16)))
    labels = np.repeat([0, 1, 2], 20)
    emb = E.l2norm(centres[labels] + 0.1 * rng.standard_normal((60, 16)))
    a = E.neighbour_agreement(emb, labels, k=5)
    assert a["agreement"] > 0.95 and abs(a["chance"] - 1 / 3) < 1e-9
    # excluding same-group neighbours: each item is its own group here, so nothing changes
    assert E.neighbour_agreement(emb, labels, k=5, groups=np.arange(60))["agreement"] > 0.95
    # if every same-label item is in the same group, no same-label neighbour is left
    assert E.neighbour_agreement(emb, labels, k=5, groups=labels)["agreement"] == 0.0

    best, arg = E.near_duplicates(emb[:5], emb[5:], threshold=0.97)
    assert best.shape == (5,) and (arg >= 0).all()
    best, _ = E.near_duplicates(emb[:5], emb[:5])
    assert np.allclose(best, 1.0, atol=1e-3)


def test_toy_encoders_and_zero_vectors(tmp_path):
    from PIL import Image
    Image.new("RGB", (32, 32), (200, 30, 30)).save(tmp_path / "a.png")
    Image.new("RGB", (32, 32), (30, 30, 200)).save(tmp_path / "b.png")
    enc = E.ImageTextEncoder("toy", device="cpu")
    emb, ok = enc.encode_images([str(tmp_path / "a.png"), str(tmp_path / "missing.png"), str(tmp_path / "b.png")])
    assert emb.dtype == np.float16 and emb.shape == (3, enc.dim) and list(ok) == [True, False, True]
    assert not emb[1].any() and abs(float(np.linalg.norm(emb[0].astype(np.float32))) - 1) < 1e-2
    t = enc.encode_texts(["CD34 positive spindle cells", "CD34 positive spindle cells", "keratin pearls"])
    assert np.allclose(t[0], t[1]) and float(t[0].astype(np.float32) @ t[2].astype(np.float32)) < 0.99
    c = E.ChunkEncoder("toy", device="cpu")
    assert c.encode(["a b c", "d e f"], ["title", ""]).shape == (2, c.dim)


def test_step_6_end_to_end(tmp_path):
    from PIL import Image

    release, sel, text, split = (tmp_path / name for name in ("mc", "sel", "text", "split"))
    release.mkdir()
    sel.mkdir()
    text.mkdir()
    split.mkdir()
    files = []
    for i, (case_id, split_name) in enumerate((("C1", "graph"), ("C2", "dev"), ("C3", "test"))):
        file_name = f"image{i}.webp"
        relpath = f"PMC1/{file_name}"
        image_path = release / relpath
        if case_id != "C3":
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (50 * i, 30, 200)).save(image_path, format="WEBP")
        files.append({
            "file": file_name, "relpath": relpath, "case_id": case_id, "caption": f"Radiology image {i}",
            "image_kind": "radiology", "image_subtype": "ct",
        })
    pd.DataFrame(files).to_parquet(sel / "radiology_images.parquet", index=False)
    pd.DataFrame([{"case_id": f"C{i}", "title": f"Case {i}"} for i in range(1, 4)]).to_parquet(
        sel / "radiology_cases.parquet", index=False
    )
    pd.DataFrame([{
        "chunk_id": "C1_0001", "case_id": "C1", "first_sent": 1, "last_sent": 1,
        "split": "graph", "text": "CT shows a left lung opacity.",
    }]).to_parquet(text / "chunks.parquet", index=False)
    pd.DataFrame([
        {"file": f["file"], "split": split_name}
        for f, split_name in zip(files, ("graph", "dev", "test"))
    ]).to_parquet(split / "image_split.parquet", index=False)
    pd.DataFrame([
        {"case_id": f["case_id"], "split": split_name}
        for f, split_name in zip(files, ("graph", "dev", "test"))
    ]).to_parquet(split / "case_split.parquet", index=False)
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True)  # noqa: E731
    enc = tmp_path / "enc"
    p = run(ROOT / "scripts/06_encode.py", "--selection-dir", sel, "--text-dir", text, "--split-dir", split,
            "--multicare-dir", release, "--out-dir", enc, "--image-model", "toy", "--text-model", "toy",
            "--device", "cpu", "--n-jobs", "0")
    assert p.returncode == 0, p.stderr
    imgs = pd.read_parquet(enc / "images_toy.parquet")
    emb = np.load(enc / "images_toy.npy")
    sel_imgs = pd.read_parquet(sel / "radiology_images.parquet")
    assert len(imgs) == len(emb) == len(sel_imgs) and emb.dtype == np.float16
    exists = {row.file: (release / row.relpath).is_file() for row in sel_imgs.itertuples(index=False)}
    assert all(ok == bool(exists[f]) for f, ok in zip(imgs["file"], imgs["ok"]))   # missing files -> ok False
    assert not emb[~imgs["ok"].values].any()
    caps = pd.read_parquet(enc / "captions_toy.parquet")
    assert len(caps) == len(np.load(enc / "captions_toy.npy"))
    used = imgs[imgs["split"] == "graph"]
    assert set(caps["caption_key"]) <= set(used["caption_key"])                    # no test captions
    chunks = pd.read_parquet(enc / "chunks_toy.parquet")
    split_of = pd.read_parquet(split / "case_split.parquet").set_index("case_id")["split"]
    assert set(chunks["case_id"].map(split_of)) <= {"graph"}
    assert len(chunks) == len(np.load(enc / "chunks_toy.npy"))
    report = (enc / "encode_report.md").read_text()
    for h in ("## Images", "## Captions", "## Text chunks", "## Checks", "Image to own caption", "leakage check"):
        assert h in report, h
    meta = json.loads((enc / "encode_meta.json").read_text())
    assert meta["image_model"]["model"] == "toy" and meta["text_model"]["dim"] == 64

    # skipping images reuses the saved image vectors for the checks
    p = run(ROOT / "scripts/06_encode.py", "--selection-dir", sel, "--text-dir", text, "--split-dir", split,
            "--multicare-dir", release, "--out-dir", enc, "--image-model", "toy", "--text-model", "toy",
            "--device", "cpu", "--skip", "images,chunks")
    assert p.returncode == 0, p.stderr
    assert "leakage check" in (enc / "encode_report.md").read_text()
