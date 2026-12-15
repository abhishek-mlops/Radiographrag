"""Download the MultiCaRe release from Zenodo, file by file, with md5 checks.

The concept record 10079369 always resolves to the newest version. Image
archives (PMC1.zip ... PMC9.zip) can be skipped, fully extracted, or filtered
so only pathology-candidate images are kept on disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path, PurePosixPath

import requests

from . import multicare_schema as S

ZENODO_API = "https://zenodo.org/api"
CONCEPT_RECORD_ID = "10079369"
TABLE_FILES = [S.DATA_DICTIONARY_FILE, S.METADATA_FILE, S.CASES_FILE, S.IMAGES_FILE, S.CASE_IMAGES_FILE]
OPTIONAL_TABLE_FILES = ["abstracts.parquet"]
CHUNK = 1 << 20


def resolve_record(record_id: str = CONCEPT_RECORD_ID, api: str = ZENODO_API, session=None) -> dict:
    """Return the record JSON for record_id; a concept id resolves to the newest version."""
    s = session or requests.Session()
    errors = []
    for url in (f"{api}/records/{record_id}/versions/latest", f"{api}/records/{record_id}"):
        try:
            r = s.get(url, timeout=60, allow_redirects=True)
            if r.status_code == 200:
                rec = r.json()
                if list_files(rec, api):
                    return rec
                errors.append(f"{url}: no files in record")
            else:
                errors.append(f"{url}: HTTP {r.status_code}")
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Could not resolve the Zenodo record:\n  " + "\n  ".join(errors))


def list_files(record: dict, api: str = ZENODO_API) -> dict[str, dict]:
    """{file name: {size, md5, url}} from a Zenodo record JSON (old and new API shapes)."""
    files = record.get("files") or []
    if isinstance(files, dict):
        files = files.get("entries") or []
        if isinstance(files, dict):
            files = list(files.values())
    rid = record.get("id") or record.get("recid")
    out = {}
    for f in files:
        key = f.get("key") or f.get("filename")
        if not key:
            continue
        links = f.get("links") or {}
        url = links.get("content") or links.get("self") or links.get("download")
        if not url or (url.rstrip("/").endswith(f"/files/{key}") and "content" not in url):
            url = f"{api}/records/{rid}/files/{key}/content"
        checksum = f.get("checksum") or ""
        md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else (checksum or None)
        out[key] = {"size": f.get("size") or f.get("filesize"), "md5": md5, "url": url}
    return out


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, md5: str | None = None, size: int | None = None, session=None,
             progress: bool = True) -> Path:
    """Stream url to dest; skip if dest already matches md5; resume a .part file when possible."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or md5sum(dest) == md5):
        if progress:
            print(f"  have {dest.name}")
        return dest
    s = session or requests.Session()
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with s.get(url, stream=True, timeout=120, headers=headers) as r:
        if start and r.status_code != 206:
            start = 0  # server ignored the range; restart
        r.raise_for_status()
        mode = "ab" if start else "wb"
        done = start
        with open(part, mode) as fh:
            for block in r.iter_content(CHUNK):
                fh.write(block)
                done += len(block)
                if progress and size:
                    print(f"\r  {dest.name}: {done / 1e6:,.0f} / {size / 1e6:,.0f} MB", end="", flush=True)
    if progress:
        print()
    if md5 and md5sum(part) != md5:
        part.unlink(missing_ok=True)
        raise IOError(f"md5 mismatch for {dest.name}; the partial file was removed, run again to retry")
    os.replace(part, dest)
    return dest


def _safe_target(root: Path, member: str) -> Path:
    target = (root / member).resolve()
    if not str(target).startswith(str(root.resolve()) + os.sep):
        raise ValueError(f"Unsafe path in archive: {member}")
    return target


def extract_images(zip_path: Path, root: Path, wanted_relpaths: set[str] | None = None) -> dict:
    """Extract images from one PMC zip into root/PMCx/PMCxy/<file>.

    wanted_relpaths=None extracts everything; otherwise only files whose name
    matches one of the wanted paths (matched by file name, placed at the
    wanted relative path, so the zip's internal folder layout does not matter).
    """
    root = Path(root)
    by_name = None
    if wanted_relpaths is not None:
        by_name = {PurePosixPath(p).name: p for p in wanted_relpaths}
    n_members = n_written = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            n_members += 1
            name = PurePosixPath(info.filename).name
            if by_name is None:
                rel = info.filename
            elif name in by_name:
                rel = by_name[name]
            else:
                continue
            target = _safe_target(root, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    block = src.read(CHUNK)
                    if not block:
                        break
                    dst.write(block)
            n_written += 1
    return {"members": n_members, "written": n_written}


def fetch_multicare(dest: Path, images: str = "pathology", record_id: str = CONCEPT_RECORD_ID,
                    api: str = ZENODO_API, keep_zips: bool = False, include_abstracts: bool = False,
                    session=None, n_jobs: int = 1) -> dict:
    """Download tables (and optionally images) into dest. images: none | pathology | all."""
    if images not in {"none", "pathology", "all"}:
        raise ValueError("images must be none, pathology or all")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    s = session or requests.Session()

    record = resolve_record(record_id, api, s)
    files = list_files(record, api)
    meta = record.get("metadata") or {}
    provenance = {
        "record_id": record.get("id"),
        "concept_record_id": record.get("conceptrecid"),
        "version": meta.get("version"),
        "publication_date": meta.get("publication_date"),
        "title": meta.get("title"),
        "files": files,
    }
    (dest / "_zenodo_record.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Zenodo record {provenance['record_id']} (version {provenance['version']}, "
          f"{provenance['publication_date']})")

    wanted_tables = TABLE_FILES + (OPTIONAL_TABLE_FILES if include_abstracts else [])
    missing = [f for f in wanted_tables if f not in files and f not in OPTIONAL_TABLE_FILES]
    if missing:
        raise RuntimeError(f"Record lacks expected files {missing}; it has {sorted(files)}")
    for name in wanted_tables:
        if name in files:
            f = files[name]
            download(f["url"], dest / name, f["md5"], f["size"], s)

    summary = {"record": provenance["record_id"], "images_mode": images, "archives": {}}
    if images == "none":
        return summary

    wanted = None
    if images == "pathology":
        from .ingest import pathology_candidate_files
        wanted = set(pathology_candidate_files(dest, n_jobs=n_jobs))
        print(f"{len(wanted):,} pathology-candidate images to extract")
        summary["pathology_candidates"] = len(wanted)

    zip_dir = dest / "_zips"
    for name in S.IMAGE_ARCHIVES:
        if name not in files:
            print(f"  {name} not in record, skipping")
            continue
        prefix = name.replace(".zip", "") + "/"
        sub = None if wanted is None else {p for p in wanted if p.startswith(prefix)}
        if sub is not None and not sub:
            summary["archives"][name] = {"skipped": "no pathology images"}
            continue
        if sub is not None and all((dest / p).exists() for p in sub):
            summary["archives"][name] = {"skipped": "all wanted images already on disk"}
            print(f"  {name}: all {len(sub):,} wanted images already on disk, skipping")
            continue
        f = files[name]
        zpath = download(f["url"], zip_dir / name, f["md5"], f["size"], s)
        counts = extract_images(zpath, dest, sub)
        summary["archives"][name] = counts
        print(f"  {name}: wrote {counts['written']:,} of {counts['members']:,} images")
        if not keep_zips:
            zpath.unlink()
    if zip_dir.exists() and not any(zip_dir.iterdir()):
        zip_dir.rmdir()
    return summary
