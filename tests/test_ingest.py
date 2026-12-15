import hashlib
import json
import shutil
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import EXPECTED_TIER, IMAGES, RECOVERED, build_fixture, relpath  # noqa: E402
from pathographrag import ingest, zenodo  # noqa: E402
from pathographrag.caption_labels import CaptionRelabeler, relabel_captions  # noqa: E402
from pathographrag import multicare_schema as S  # noqa: E402


@pytest.fixture()
def release(tmp_path):
    return build_fixture(tmp_path / "multicare")


def by_file(df):
    return df.set_index("file")


ABC = [S.TIER_AGREE, S.TIER_GT_ONLY, S.TIER_ML_UNLABELLED]


def sel(root, **kw):
    """Selection with tiers A, B and C kept, so tests can exercise all tier mechanics."""
    kw.setdefault("keep_tiers", ABC)
    return ingest.select_pathology(root, **kw)


# --- helpers -----------------------------------------------------------------
@pytest.mark.parametrize("cell,expected", [
    ("['pathology', 'h&e']", ["pathology", "h&e"]),
    ("[]", []),
    ("", []),
    (float("nan"), []),
    (None, []),
    (["a", None], ["a"]),
    ("not a list", ["not a list"]),
])
def test_parse_list_cell(cell, expected):
    assert ingest.parse_list_cell(cell) == expected


def test_most_specific_stains_drops_parents():
    assert ingest.most_specific_stains(["pathology", "immunostaining", "ihc"]) == ["ihc"]
    assert ingest.most_specific_stains(["immunostaining", "ihc", "immunofluorescence"]) == ["immunofluorescence"]
    assert ingest.most_specific_stains(["h&e", "congo_red"]) == ["congo_red", "h&e"]
    assert ingest.most_specific_stains(["no_ihc", "radiology"]) == []


def test_image_relpath():
    assert ingest.image_relpath("PMC10000728_fmed-09-985235-g001_A_1_3.webp") == \
        "PMC1/PMC10/PMC10000728_fmed-09-985235-g001_A_1_3.webp"


# --- selection ----------------------------------------------------------------
def test_tiers_and_exclusions(release):
    r = sel(release)
    kept, excl = by_file(r.images), by_file(r.excluded_images)
    for f, tier in EXPECTED_TIER.items():
        row = kept.loc[f] if f in kept.index else excl.loc[f]
        assert row["tier"] == tier, f
    assert excl.loc["PMC200002_f1_B_2_3.webp", "exclusion_reason"] == "caption_names_other_image_type"
    assert excl.loc["PMC200002_f2_B_2_2.webp", "exclusion_reason"] == "caption_names_other_image_type"
    assert excl.loc["PMC400004_f1_undivided_1_1.webp", "exclusion_reason"] == "case_not_found"
    # radiology images are never candidates
    assert "PMC200002_f1_C_3_3.webp" not in kept.index and "PMC200002_f1_C_3_3.webp" not in excl.index
    assert len(kept) == 9
    assert r.stats["candidates_by_tier"] == {
        "A_agree": 7, "B_caption_only": 2, "C_ml_only_no_caption_type": 1, "D_ml_only_caption_conflict": 2}


def test_stain_resolution(release):
    kept = by_file(sel(release).images)
    assert list(kept.loc["PMC100001_f1_B_2_2.webp", "stains"]) == ["ihc"]
    assert not kept.loc["PMC100001_f1_B_2_2.webp", "stain_conflict"]   # ihc vs ML immunostaining is consistent
    assert list(kept.loc["PMC100001_f3_undivided_1_1.webp", "stains"]) == ["congo_red"]
    assert kept.loc["PMC200002_f1_A_1_3.webp", "stain_source"] == "ml"
    assert kept.loc["PMC300003_f2_undivided_1_1.webp", "pathology_implied_by_stain"]
    assert kept.loc["PMC300003_f3_A_1_2.webp", "stain_primary"] == "h&e"
    assert kept.loc["PMC300003_f3_A_1_2.webp", "stain_conflict"]          # caption h&e vs ML giemsa
    assert kept.loc["PMC300003_f3_B_2_2.webp", "stain_primary"] == "multiple"


def test_flags(release):
    kept = by_file(sel(release).images)
    assert kept.loc["PMC100001_f3_undivided_1_1.webp", "is_undivided"]
    assert not kept.loc["PMC100001_f1_A_1_2.webp", "is_undivided"]
    assert kept.loc["PMC100001_f1_A_1_2.webp", "n_text_references"] == 1
    assert not kept.loc["PMC300003_f3_B_2_2.webp", "image_exists"]
    assert kept.loc["PMC100001_f1_A_1_2.webp", "image_exists"]


def test_cases_articles_companions(release):
    r = sel(release)
    cases = r.cases.set_index("case_id")
    assert set(cases.index) == {"PMC100001_01", "PMC100001_02", "PMC200002_01", "PMC300003_01"}
    assert cases.loc["PMC100001_01", "n_pathology_images"] == 2
    assert cases.loc["PMC100001_01", "n_pathology_images_text_referenced"] == 1
    assert cases.loc["PMC200002_01", "has_radiology_images"]
    assert cases.loc["PMC200002_01", "n_images_total"] == 5
    assert cases.loc["PMC100001_02", "n_pathology_images"] == 2
    assert cases.loc["PMC100001_01", "year"] == 2015
    assert pd.isna(cases.loc["PMC300003_01", "age"])
    assert set(r.articles["pmcid"]) == {"PMC100001", "PMC200002", "PMC300003"}
    # companions: the CT and the two tier-D images of a kept case
    assert set(r.companion_images["file"]) == {
        "PMC200002_f1_C_3_3.webp", "PMC200002_f1_B_2_3.webp", "PMC200002_f2_B_2_2.webp"}
    comp = r.companion_images.set_index("file")
    assert comp.loc["PMC200002_f1_B_2_3.webp", "resolved_image_type"] == "medical_photograph"
    assert comp.loc["PMC200002_f2_B_2_2.webp", "resolved_image_type"] == "medical_photograph"
    assert list(cases.loc["PMC200002_01", "image_types_present"]) == ["medical_photograph", "pathology", "radiology"]
    assert r.stats["kept"]["companion_image_types"] == {"medical_photograph": 2, "radiology": 1}


def test_keep_tier_d(release):
    r = sel(release, keep_tiers=ABC + [S.TIER_ML_CONFLICT])
    assert {"PMC200002_f1_B_2_3.webp", "PMC200002_f2_B_2_2.webp"} <= set(r.images["file"])
    assert len(r.images) == 11


def test_require_image_files(release):
    r = sel(release, require_image_files=True)
    assert "PMC300003_f3_B_2_2.webp" not in set(r.images["file"])
    assert r.stats["excluded_by_reason"]["image_file_missing"] == 1


def test_pilot_keeps_whole_articles(release):
    r = sel(release, pilot_articles=1, seed=1)
    assert r.images["pmcid"].nunique() == 1
    pmcid = r.images["pmcid"].iloc[0]
    full = sel(release)
    assert len(r.images) == int((full.images["pmcid"] == pmcid).sum())


def test_write_outputs(release, tmp_path):
    r = sel(release)
    out = tmp_path / "out"
    paths = ingest.write_outputs(r, out, root=release, copy_images=True)
    imgs = pd.read_parquet(paths["pathology_images"])
    assert len(imgs) == 9 and isinstance(imgs.loc[0, "stains"].tolist(), list)
    assert len(pd.read_parquet(paths["pathology_cases"])) == 4
    assert (out / "pathology_files.txt").read_text().split() == list(imgs["relpath"])
    report = Path(paths["report"]).read_text()
    assert "# Step 1 data card" in report and "A_agree" in report and "congo_red" in report
    assert "Caption labels recovered" in report and "Fidelity check" in report
    assert json.loads(Path(paths["stats"]).read_text())["kept"]["images_copied"] == 8
    assert (out / "images" / relpath("PMC100001_f1_A_1_2.webp")).exists()


def test_missing_required_column(release):
    df = pd.read_csv(release / "captions_and_labels.csv").drop(columns=["image_type"])
    df.to_csv(release / "captions_and_labels.csv", index=False)
    with pytest.raises(ValueError, match="image_type"):
        sel(release)


def test_missing_release_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="whole_multicare_dataset"):
        ingest.select_pathology(tmp_path)


# --- caption recovery ------------------------------------------------------------
def test_recovered_caption_labels(release):
    r = sel(release)
    kept, excl = by_file(r.images), by_file(r.excluded_images)
    for f in RECOVERED:
        row = kept.loc[f] if f in kept.index else excl.loc[f]
        assert row["caption_evidence"] == "recovered", f
    # caption says H&E histology, ML says skin photo: kept as caption-only
    b = kept.loc["PMC200002_f2_A_1_2.webp"]
    assert b["tier"] == "B_caption_only" and list(b["stains"]) == ["h&e"] and b["stain_source"] == "caption"
    # caption says clinical photograph, ML says pathology: excluded
    assert excl.loc["PMC200002_f2_B_2_2.webp", "tier"] == "D_ml_only_caption_conflict"
    # emptied by a stain conflict: still pathology, stain from caption, conflict flagged
    a = kept.loc["PMC100001_f4_undivided_1_1.webp"]
    assert a["tier"] == "A_agree" and list(a["stains"]) == ["h&e"] and a["stain_conflict"]
    assert kept.loc["PMC100001_f1_A_1_2.webp", "caption_evidence"] == "released"
    assert kept.loc["PMC200002_f1_A_1_3.webp", "caption_evidence"] == "none"
    assert r.stats["caption_recovery"]["images_with_emptied_caption_labels_recovered"] == 3


def test_recovery_fidelity_check(release):
    chk = sel(release).stats["caption_recovery"]["check_against_released_labels"]
    assert chk["images_compared"] == 10
    assert chk["image_type_match_share"] == 1.0
    assert chk["stain_match_share"] == 1.0


def test_no_caption_recovery_reproduces_release_behaviour(release):
    r = sel(release, recover_captions=False)
    tiers = by_file(pd.concat([r.images, r.excluded_images]))["tier"]
    assert "PMC200002_f2_A_1_2.webp" not in tiers.index          # ML says photo, caption unseen
    assert tiers["PMC200002_f2_B_2_2.webp"] == "C_ml_only_no_caption_type"
    assert tiers["PMC100001_f4_undivided_1_1.webp"] == "C_ml_only_no_caption_type"
    assert r.stats["caption_recovery"]["check_against_released_labels"] is None


def test_relabeler_matching_rules():
    rl = CaptionRelabeler()
    assert rl.raw_labels("Ultrasound-guided biopsy") == []                      # blocker beats 'ultrasound'
    assert "slit_lamp_photograph" in rl.raw_labels("Slit lamp photograph")      # longest match wins
    assert "medical_photograph" not in rl.raw_labels("Slit lamp photograph")
    assert "mass" not in rl.raw_labels("CT showed no mass")                     # absent assertion
    assert "mass" in rl.raw_labels("CT showed a mass")
    assert rl.raw_labels("H&E STAIN") == ["h&e"]                                # case-insensitive
    assert "ct" not in rl.raw_labels("Doctor")                                  # whole-token matches only
    assert rl.raw_labels(float("nan")) == [] and rl.raw_labels(None) == []
    assert rl.types_and_stains(["immunostaining", "ihc"]) == (["pathology"], ["ihc", "immunostaining"])
    assert rl.types_and_stains(["colonoscopy"]) == (["endoscopy"], [])


def test_relabeler_matches_reports_phrases():
    rl = CaptionRelabeler()
    assert rl.matches("Histopathology showing spindle cells (H&E, ×200).") == [
        ("cells", ("pathology",)), ("h&e", ("h&e",))]
    assert rl.matches(None) == [] and rl.matches("") == []


def test_audit_tool_runs(release, tmp_path):
    import subprocess
    out = tmp_path / "audit"
    p = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "audit_tiers.py"),
                        "--multicare-dir", str(release), "--out-dir", str(out), "--per-tier", "5"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    audit = json.loads((out / "audit.json").read_text())
    assert audit["fidelity"]["images_compared"] == 10 and audit["fidelity"]["exact_match"] == 10
    assert audit["tier_b"]["images"] == 2
    sample = pd.read_csv(out / "review_sample.csv")
    assert set(sample["tier"]) == set(EXPECTED_TIER.values())
    assert "data:image/webp;base64," in (out / "review_sheet.html").read_text()


def test_relabel_captions_parallel_matches_serial():
    caps = [c for *_, c in IMAGES] * 400
    assert relabel_captions(caps, n_jobs=2, chunk=500) == relabel_captions(caps, n_jobs=1)


# --- downloader ----------------------------------------------------------------
def test_list_files_shapes():
    new = {"id": 7, "files": [{"key": "cases.parquet", "size": 10, "checksum": "md5:abc",
                               "links": {"self": "https://z/api/records/7/files/cases.parquet/content"}}]}
    legacy = {"id": 7, "files": [{"key": "cases.parquet", "size": 10, "checksum": "md5:abc",
                                  "links": {"self": "https://z/api/files/bucket-1/cases.parquet"}}]}
    meta_link = {"id": 7, "files": [{"key": "cases.parquet", "size": 10, "checksum": "md5:abc",
                                     "links": {"self": "https://z/api/records/7/files/cases.parquet"}}]}
    entries = {"id": 7, "files": {"entries": {"cases.parquet": {"key": "cases.parquet", "size": 10, "checksum": "md5:abc"}}}}
    assert zenodo.list_files(new, "https://z/api")["cases.parquet"]["url"].endswith("/content")
    assert zenodo.list_files(legacy, "https://z/api")["cases.parquet"]["url"].endswith("bucket-1/cases.parquet")
    assert zenodo.list_files(meta_link, "https://z/api")["cases.parquet"]["url"].endswith("/content")
    got = zenodo.list_files(entries, "https://z/api")["cases.parquet"]
    assert got["md5"] == "abc" and got["url"] == "https://z/api/records/7/files/cases.parquet/content"


def test_extract_images_filters_by_name(tmp_path):
    src = build_fixture(tmp_path / "src", with_image_files=False)
    dest = tmp_path / "dest"
    wanted = {relpath("PMC100001_f1_A_1_2.webp")}
    counts = zenodo.extract_images(src / "_zips_src" / "PMC1.zip", dest, wanted)
    assert counts == {"members": 4, "written": 1}
    assert (dest / relpath("PMC100001_f1_A_1_2.webp")).exists()
    assert not (dest / relpath("PMC100001_f1_B_2_2.webp")).exists()


class _FakeZenodo:
    """Serve the fixture as if it were a Zenodo record."""

    def __init__(self, src: Path, corrupt: str | None = None):
        self.src = src
        self.files_dir = src / "_served"
        self.files_dir.mkdir()
        names = ["data_dictionary.csv", "metadata.parquet", "cases.parquet", "captions_and_labels.csv",
                 "case_images.parquet"]
        for n in names:
            shutil.copy(src / n, self.files_dir / n)
        for z in (src / "_zips_src").iterdir():
            shutil.copy(z, self.files_dir / z.name)
        handler = partial(SimpleHTTPRequestHandler, directory=str(src))
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.api = f"{base}/api"
        files = []
        for p in sorted(self.files_dir.iterdir()):
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if p.name == corrupt:
                md5 = "0" * 32
            files.append({"key": p.name, "size": p.stat().st_size, "checksum": f"md5:{md5}",
                          "links": {"content": f"{base}/_served/{p.name}"}})
        rec = {"id": 999, "conceptrecid": "10079369", "metadata": {"version": "test", "publication_date": "2026-01-01"},
               "files": files}
        latest = src / "api" / "records" / "10079369" / "versions" / "latest"
        latest.parent.mkdir(parents=True)
        latest.write_text(json.dumps(rec))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_fetch_pathology_only(tmp_path):
    src = build_fixture(tmp_path / "src", with_image_files=False)
    server = _FakeZenodo(src)
    try:
        dest = tmp_path / "dl"
        summary = zenodo.fetch_multicare(dest, images="pathology", api=server.api)
    finally:
        server.close()
    candidates = {relpath(f) for f in EXPECTED_TIER}
    assert summary["pathology_candidates"] == len(candidates)
    on_disk = {str(p.relative_to(dest)) for p in dest.glob("PMC*/PMC*/*.webp")}
    assert on_disk == candidates                       # radiology images were not extracted
    assert "PMC9.zip" in summary["archives"] and summary["archives"]["PMC9.zip"] == {"skipped": "no pathology images"}
    assert not (dest / "_zips").exists()               # zips removed after extraction
    assert json.loads((dest / "_zenodo_record.json").read_text())["record_id"] == 999
    r = sel(dest)                  # step 1 runs on the download
    assert len(r.images) == 9 and r.images["image_exists"].all()


def test_fetch_detects_md5_mismatch(tmp_path):
    src = build_fixture(tmp_path / "src", with_image_files=False)
    server = _FakeZenodo(src, corrupt="cases.parquet")
    try:
        with pytest.raises(IOError, match="md5 mismatch"):
            zenodo.fetch_multicare(tmp_path / "dl", images="none", api=server.api)
    finally:
        server.close()
    assert not (tmp_path / "dl" / "cases.parquet.part").exists()


def test_fetch_rerun_skips_complete_archives(tmp_path):
    src = build_fixture(tmp_path / "src", with_image_files=False)
    server = _FakeZenodo(src)
    try:
        dest = tmp_path / "dl"
        zenodo.fetch_multicare(dest, images="pathology", api=server.api)
        again = zenodo.fetch_multicare(dest, images="pathology", api=server.api)
        (dest / relpath("PMC100001_f1_A_1_2.webp")).unlink()
        third = zenodo.fetch_multicare(dest, images="pathology", api=server.api)
    finally:
        server.close()
    assert again["archives"]["PMC1.zip"] == {"skipped": "all wanted images already on disk"}
    assert third["archives"]["PMC1.zip"]["written"] >= 1
    assert third["archives"]["PMC2.zip"] == {"skipped": "all wanted images already on disk"}


# --- image check ---------------------------------------------------------------
FAKE_KINDS = {
    "PMC100001_f1_A_1_2.webp": "chart",             # A with microscopy wording: kept on wording
    "PMC100001_f1_B_2_2.webp": "micrograph",
    "PMC100001_f3_undivided_1_1.webp": "micrograph",  # B: dropped unless rescue_b
    "PMC200002_f1_A_1_3.webp": "chart",             # C: dropped
    "PMC200002_f1_B_2_3.webp": "micrograph",        # D: kept
    "PMC300003_f2_undivided_1_1.webp": "gross",     # A: kept as gross, stain blanked
    "PMC300003_f3_A_1_2.webp": "micrograph",
    # PMC300003_f3_B_2_2 has no score (file missing): A with wording, kept
    "PMC400004_f1_undivided_1_1.webp": "micrograph",  # no case: dropped
    "PMC200002_f2_A_1_2.webp": "micrograph",        # B
    "PMC200002_f2_B_2_2.webp": "clinical_photo",    # D: dropped
    "PMC100001_f4_undivided_1_1.webp": "radiology",  # A with wording: kept
}


def fake_scores():
    rows = []
    for f, kind in FAKE_KINDS.items():
        rows.append({"file": f, "image_kind": kind, "readable": True,
                     "p_micrograph": 0.9 if kind == "micrograph" else 0.05,
                     "p_gross": 0.8 if kind == "gross" else 0.02})
    df = pd.DataFrame(rows)
    df["p_pathology"] = df["p_micrograph"] + df["p_gross"]
    return df


def test_default_keep_tiers_are_a_and_c(release):
    r = ingest.select_pathology(release)
    excl = by_file(r.excluded_images)
    assert excl.loc["PMC200002_f2_A_1_2.webp", "exclusion_reason"] == "tier_not_kept:B_caption_only"
    assert set(r.images["tier"]) == {"A_agree", "C_ml_only_no_caption_type"}
    assert set(r.images["image_kind"]) == {"not_checked"}


@pytest.mark.parametrize("tier,kind,wording,kw,expected", [
    ("A_agree", "micrograph", False, {}, None),
    ("A_agree", "chart", True, {}, None),
    ("A_agree", "chart", False, {}, "image_check:chart"),
    ("A_agree", "gross", False, {}, None),
    ("A_agree", "gross", True, {"keep_gross": False}, "gross_specimen"),
    ("B_caption_only", "micrograph", True, {}, "caption_only_tier_B"),
    ("B_caption_only", "micrograph", False, {"rescue_b": True}, None),
    ("C_ml_only_no_caption_type", "micrograph", False, {}, None),
    ("C_ml_only_no_caption_type", "radiology", True, {}, "image_check:radiology"),
    ("D_ml_only_caption_conflict", "gross", False, {}, None),
    ("D_ml_only_caption_conflict", "not_scored", True, {}, "image_check:not_scored"),
])
def test_decide_with_image(tier, kind, wording, kw, expected):
    assert ingest.decide_with_image(tier, kind, wording, **kw) == expected


def test_select_with_image_scores(release):
    r = ingest.select_pathology(release, image_scores=fake_scores())
    kept, excl = by_file(r.images), by_file(r.excluded_images)
    assert set(kept.index) == {
        "PMC100001_f1_A_1_2.webp", "PMC100001_f1_B_2_2.webp", "PMC200002_f1_B_2_3.webp",
        "PMC300003_f2_undivided_1_1.webp", "PMC300003_f3_A_1_2.webp", "PMC300003_f3_B_2_2.webp",
        "PMC100001_f4_undivided_1_1.webp"}
    assert excl.loc["PMC100001_f3_undivided_1_1.webp", "exclusion_reason"] == "caption_only_tier_B"
    assert excl.loc["PMC200002_f1_A_1_3.webp", "exclusion_reason"] == "image_check:chart"
    assert excl.loc["PMC200002_f2_B_2_2.webp", "exclusion_reason"] == "image_check:clinical_photo"
    assert excl.loc["PMC400004_f1_undivided_1_1.webp", "exclusion_reason"] == "case_not_found"
    gross = kept.loc["PMC300003_f2_undivided_1_1.webp"]
    assert gross["image_kind"] == "gross" and list(gross["stains"]) == [] and gross["stain_primary"] == "none"
    assert kept.loc["PMC300003_f3_B_2_2.webp", "image_kind"] == "not_scored"
    ic = r.stats["image_check"]
    assert ic["enabled"] and ic["candidates_not_scored"] == 1 and ic["tier_a_kept_by_wording_only"] == 3
    report = ingest.render_report(r.stats)
    assert "## Image check" in report and "Selection rules (image check)" in report
    r2 = ingest.select_pathology(release, image_scores=fake_scores(), keep_gross=False, rescue_b=True)
    assert by_file(r2.excluded_images).loc["PMC300003_f2_undivided_1_1.webp", "exclusion_reason"] == "gross_specimen"
    assert "PMC100001_f3_undivided_1_1.webp" in set(r2.images["file"])


def test_evaluate_selection_tool(release, tmp_path):
    import subprocess
    sel_dir = tmp_path / "sel"
    ingest.write_outputs(ingest.select_pathology(release, image_scores=fake_scores()), sel_dir)
    review = pd.DataFrame([
        {"file": "PMC100001_f1_B_2_2.webp", "verdict": "y", "notes": ""},       # kept, right
        {"file": "PMC100001_f1_A_1_2.webp", "verdict": "n", "notes": "chart"},  # kept, wrong
        {"file": "PMC200002_f1_A_1_3.webp", "verdict": "y", "notes": ""},       # dropped, wrong
        {"file": "PMC300003_f2_undivided_1_1.webp", "verdict": "g", "notes": ""},
        {"file": "PMC200002_f2_A_1_2.webp", "verdict": "n", "notes": ""},       # B dropped, right
    ])
    review.to_csv(tmp_path / "review.csv", index=False)
    tool = str(Path(__file__).resolve().parents[1] / "tools" / "evaluate_selection.py")
    out = tmp_path / "eval"
    p = subprocess.run([sys.executable, tool, "--review", str(tmp_path / "review.csv"), "--selection-dir", str(sel_dir),
                        "--multicare-dir", str(release), "--out-dir", str(out), "--blind-kept", "3",
                        "--blind-dropped", "2"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "Precision" in p.stdout and "2/3 = 66.7%" in p.stdout     # 2 of 3 kept reviewed are y or g
    assert "Recall, reviewed micrographs kept: 1/2" in p.stdout
    dis = pd.read_csv(out / "disagreements.csv")
    assert set(dis["file"]) == {"PMC100001_f1_A_1_2.webp", "PMC200002_f1_A_1_3.webp"}
    blind = pd.read_csv(out / "blind_review.csv")
    key = pd.read_csv(out / "blind_key.csv")
    assert list(blind.columns) == ["review_id", "verdict", "notes"]
    assert not set(key["file"]) & set(review["file"])                  # fresh images only
    assert set(key["decision"]) <= {"kept", "dropped"} and len(key) == 4  # only 1 image-dropped left in the pool
    html_text = (out / "blind_review.html").read_text()
    assert "data:image/webp;base64," in html_text and "kept" not in html_text.split("<main>")[1]
    blind["verdict"] = ["y" if d == "kept" else "n" for d in key["decision"]]
    blind.to_csv(out / "blind_filled.csv", index=False)
    p2 = subprocess.run([sys.executable, tool, "--score-blind", str(out / "blind_filled.csv"),
                         "--blind-key", str(out / "blind_key.csv")], capture_output=True, text=True)
    assert p2.returncode == 0, p2.stderr
    assert "3/3 = 100.0%" in p2.stdout and "PASS" in p2.stdout


def test_image_scorer_with_random_model(release):
    pytest.importorskip("open_clip")
    from pathographrag.image_check import ImageScorer, KIND_PROMPTS
    paths = [str(release / relpath(f)) for f, *_ in IMAGES]
    scores, emb = ImageScorer("ViT-B-16", device="cpu").score(paths, batch_size=4, num_workers=0, progress=False)
    assert len(scores) == len(paths) and emb.shape[0] == len(paths)
    missing = [i for i, (f, *_rest) in enumerate(IMAGES) if f == "PMC300003_f3_B_2_2.webp"][0]
    assert not scores.loc[missing, "readable"] and scores.loc[missing, "image_kind"] == "unreadable"
    assert scores["readable"].sum() == len(paths) - 1
    probs = scores[[f"p_{k}" for k in KIND_PROMPTS]].sum(axis=1)
    assert ((probs - 1).abs() < 1e-3).all()


def test_score_images_script_then_select(release, tmp_path):
    pytest.importorskip("open_clip")
    import subprocess
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "scores" / "image_scores.parquet"
    p = subprocess.run([sys.executable, str(root / "scripts" / "01a_score_images.py"), "--multicare-dir", str(release),
                        "--out", str(out), "--device", "cpu", "--n-jobs", "1", "--batch-size", "4",
                        "--model", "ViT-B-16"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    sc = pd.read_parquet(out)
    assert len(sc) == len(EXPECTED_TIER) and set(sc["tier"]) == set(EXPECTED_TIER.values())
    assert (out.parent / "image_scores_embeddings.npy").exists() and (out.parent / "image_scores_meta.json").exists()
    p2 = subprocess.run([sys.executable, str(root / "scripts" / "01_select_pathology.py"), "--multicare-dir",
                         str(release), "--out-dir", str(tmp_path / "sel"), "--image-scores", str(out)],
                        capture_output=True, text=True)
    assert p2.returncode == 0, p2.stderr
    assert "Kept by image kind" in p2.stdout
