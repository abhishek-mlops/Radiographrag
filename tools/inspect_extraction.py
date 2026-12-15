#!/usr/bin/env python3
"""Read through a step 5 run: errors, unmatched quotes, dropped markers and sample outputs.

    python3.10 tools/inspect_extraction.py --extract-dir data/interim/05_extract \
        --text-dir data/interim/04_text --selection-dir data/interim/01_pathology \
        --out data/interim/05_extract/inspect.md

Writes one markdown file meant to be read top to bottom (and sent back for review):
  1. errors, with the item they came from;
  2. marker quotes not found in the source text, next to the sentence the model cited;
  3. entries dropped as not a marker result, by reason; the diagnosis-sentence check (what the
     benchmark hides), cases whose diagnosis is not found in the text, and veterinary cases;
  4. how the free-text diagnosis basis was normalised;
  5. marker names that are not canonical yet (candidates for resources/marker_synonyms.json);
  6. sample cases (diagnosis, the tagged diagnosis sentences, markers) and sample captions.
Only graph and dev items are sampled in section 6, so test answers are not read during development.
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.markers import synonyms  # noqa: E402

SIGN = {"positive": "+", "negative": "−", "equivocal": "?", "not_stated": "·"}


def short(text, n=260) -> str:
    t = " ".join(str(text if text is not None and not (isinstance(text, float) and pd.isna(text)) else "").split())
    return (t[: n - 1] + "…" if len(t) > n else t).replace("|", "/")


def marker_list(rows: pd.DataFrame) -> str:
    out = []
    for r in rows.itertuples():
        s = f"{r.marker} {SIGN.get(r.result, '·')}"
        if pd.notna(r.percent):
            s += f" {r.percent:g}%"
        if r.marker_type != "ihc":
            s += f" ({r.marker_type})"
        out.append(s)
    return "; ".join(out) or "none"


def read(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def errors_section(df: pd.DataFrame, key: str, label: str, n: int) -> list[str]:
    e = df[df["error"].notna()].drop_duplicates(key)
    lines = [f"### {label}: {len(e):,} with errors", ""]
    for r in e.head(n).itertuples():
        lines.append(f"- `{getattr(r, key)}`: {short(r.error, 400)}")
    return lines + ([f"- … {len(e) - n:,} more"] if len(e) > n else []) + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract-dir", required=True, type=Path)
    ap.add_argument("--text-dir", required=True, type=Path)
    ap.add_argument("--selection-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="Default: <extract-dir>/inspect.md")
    ap.add_argument("--n", type=int, default=25, help="Rows shown per list")
    ap.add_argument("--n-samples", type=int, default=12, help="Sample cases and captions shown")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = args.extract_dir
    out_path = args.out or d / "inspect.md"
    rng = random.Random(args.seed)

    cases, cmark, cdrop = (read(d / f) for f in ("case_extraction.parquet", "case_markers.parquet",
                                                 "case_dropped_markers.parquet"))
    caps, imark, idrop = (read(d / f) for f in ("caption_extraction.parquet", "image_markers.parquet",
                                                "caption_dropped_markers.parquet"))
    if cases is None and caps is None:
        sys.exit(f"No step 5 tables in {d}")
    sentences = pd.read_parquet(args.text_dir / "sentences.parquet", columns=["case_id", "sent_id", "text"])
    sent = {(c, s): t for c, s, t in zip(sentences["case_id"], sentences["sent_id"], sentences["text"])}
    caption_of = pd.read_parquet(args.selection_dir / "pathology_images.parquet",
                                 columns=["file", "caption"]).set_index("file")["caption"].to_dict()

    md = ["# Step 5 inspection", "",
          f"Run: `{d}`. Sections: errors, unmatched quotes, dropped entries, diagnosis basis, "
          "non-canonical marker names, samples.", ""]

    # 1. errors ------------------------------------------------------------------
    md += ["## 1. Errors", ""]
    if caps is not None:
        md += errors_section(caps, "caption_key", "Captions", args.n)
    if cases is not None:
        md += errors_section(cases, "case_id", "Cases", args.n)

    # 2. quotes not found -------------------------------------------------------------
    md += ["## 2. Marker quotes not found in the source text", "",
           "A quote that is not in the text can mean a paraphrase (harmless) or an invented result (harmful). "
           "Check that the marker and result are really in the cited sentence or caption.", ""]
    if cmark is not None and len(cmark):
        bad = cmark[cmark["quote_match"] == "none"]
        approx = cmark[cmark["quote_match"] == "approximate"]
        md += [f"### Cases: {len(bad):,} not found, {len(approx):,} approximate, of {len(cmark):,}", ""]
        if len(bad):
            md += ["| Case | Marker | Result | Quote | Cited sentence |", "| --- | --- | --- | --- | --- |"]
        for r in bad.sample(min(args.n, len(bad)), random_state=args.seed).itertuples():
            cited = sent.get((r.case_id, r.sent_id), "") if pd.notna(r.sent_id) else ""
            md.append(f"| {r.case_id} | {r.marker} ({short(r.marker_raw, 40)}) | {r.result} | {short(r.quote, 160)} | "
                      f"{'S' + str(int(r.sent_id)) + ': ' if pd.notna(r.sent_id) else 'none cited'}{short(cited, 220)} |")
        md.append("")
        if len(approx):
            md += ["Approximate matches (should be paraphrases of the cited sentence):", "",
                   "| Case | Marker | Result | Quote | Cited sentence |", "| --- | --- | --- | --- | --- |"]
            for r in approx.sample(min(10, len(approx)), random_state=args.seed).itertuples():
                cited = sent.get((r.case_id, r.sent_id), "") if pd.notna(r.sent_id) else ""
                md.append(f"| {r.case_id} | {r.marker} | {r.result} | {short(r.quote, 120)} | "
                          f"{'S' + str(int(r.sent_id)) + ': ' if pd.notna(r.sent_id) else 'none cited'}"
                          f"{short(cited, 220)} |")
            md.append("")
        if cdrop is not None and len(cdrop) and (cdrop["reason"] == "quote_not_in_text").any():
            gone = cdrop[cdrop["reason"] == "quote_not_in_text"]
            md += [f"Dropped because the quote is not in the case text: {len(gone):,} (listed in section 3).", ""]
    if imark is not None and len(imark):
        bad = imark[imark["quote_match"] == "none"].drop_duplicates(["case_id", "marker", "quote"])
        md += [f"### Captions: {int((imark['quote_match'] == 'none').sum()):,} not found of {len(imark):,}", ""]
        if len(bad):
            md += ["| File | Marker | Result | Quote | Caption |", "| --- | --- | --- | --- | --- |"]
        for r in bad.sample(min(args.n, len(bad)), random_state=args.seed).itertuples():
            md.append(f"| {r.file} | {r.marker} | {r.result} | {short(r.quote, 140)} | "
                      f"{short(caption_of.get(r.file), 240)} |")
        md.append("")

    # 3. dropped -----------------------------------------------------------------------
    md += ["## 3. Entries dropped as not a marker result", "",
           "These are kept out of the marker tables. If a real marker result shows up here, the rule that "
           "dropped it needs changing.", ""]
    for name, df in (("Cases", cdrop), ("Captions", idrop)):
        if df is None or not len(df):
            md += [f"### {name}: none dropped", ""]
            continue
        md += [f"### {name}: {len(df):,} dropped", ""]
        for reason, g in df.groupby("reason"):
            names = g["marker_raw"].str.strip().value_counts().head(15)
            md += [f"- **{reason}** ({len(g):,}): " + ", ".join(f"{short(k, 50)} ×{v}" for k, v in names.items())]
        md.append("")

    # 3b. diagnosis sentences ----------------------------------------------------------
    if cases is not None and "mask_sentences" in cases:
        dev = cases[cases["split"].isin(["graph", "dev"]) & cases["error"].isna()]
        md += ["## 3b. Diagnosis sentences (graph and dev)", "",
               "The benchmark hides `mask_sentences`: the model's tags that name the diagnosis plus any other "
               "sentence that names it. Check that the left-visible ones really do not give the answer away, "
               "and that the added ones really name it.", ""]
        rows_removed, rows_added = [], []
        for r in dev.itertuples():
            for sid in r.diagnosis_sentences_removed:
                rows_removed.append((r.case_id, r.final_diagnosis, sid))
            for sid in sorted(set(r.diagnosis_mentions) - set(r.diagnosis_sentences_model)):
                rows_added.append((r.case_id, r.final_diagnosis, sid))
        for title, rows in (("Tagged by the model but left visible (evidence only)", rows_removed),
                            ("Not tagged by the model but masked (they name the diagnosis)", rows_added)):
            md += [f"### {title}: {len(rows):,}", ""]
            if rows:
                md += ["| Case | Final diagnosis | Sentence |", "| --- | --- | --- |"]
                for cid, dx, sid in rng.sample(rows, min(args.n, len(rows))):
                    md.append(f"| {cid} | {short(dx, 70)} | S{sid}: {short(sent.get((cid, sid)), 260)} |")
            md.append("")
        nm = dev[dev["diagnosis_stated"] & ~dev["diagnosis_in_text"]]
        md += [f"### Diagnosis stated but not found named in the text: {len(nm):,}", "",
               "Either the model paraphrased the name (fine; extend diagnosis.py) or the diagnosis is not "
               "really in the text (then the case is rightly not eligible).", ""]
        md += [f"- {r.case_id}: {short(r.final_diagnosis, 120)}" for r in nm.head(args.n).itertuples()] + [""]
        vet = cases[cases["veterinary"]]
        md += [f"### Veterinary cases: {len(vet):,}", ""]
        md += [f"- {r.case_id} ({r.split}): {short(r.final_diagnosis, 100) or '—'}" for r in vet.head(args.n).itertuples()]
        md.append("")

    # 4. diagnosis basis ---------------------------------------------------------------
    if cases is not None and "diagnosis_basis_raw" in cases:
        b = cases[cases["error"].isna()].copy()
        b["raw"] = b["diagnosis_basis_raw"].fillna("(none)").map(lambda x: short(x, 60).lower())
        tab = b.groupby(["diagnosis_basis", "raw"], dropna=False).size().sort_values(ascending=False).head(args.n)
        md += ["## 4. Diagnosis basis: model wording → normalised", "",
               "| Normalised | Model wording | Cases |", "| --- | --- | ---: |"]
        md += [f"| {nb if isinstance(nb, str) else 'not stated'} | {raw} | {n:,} |" for (nb, raw), n in tab.items()]
        md.append("")

    # 5. non-canonical names -------------------------------------------------------------
    canon_values = set(synonyms().values())
    allm = pd.concat([x for x in (cmark, imark) if x is not None and len(x)], ignore_index=True) \
        if any(x is not None and len(x) for x in (cmark, imark)) else None
    if allm is not None:
        ihc = allm[allm["marker_type"] != "histochemical"]
        odd = ihc[~ihc["marker"].isin(canon_values) & ~ihc["marker"].str.fullmatch(r"(CD|CK)\d+[a-z]?(/\d+)?")]
        top = odd["marker"].value_counts().head(40)
        md += ["## 5. Marker names not in the synonym list", "",
               "Frequent names here are either fine as they are or need an entry in "
               "`pathographrag/resources/marker_synonyms.json` (key: lower-case letters, digits and '/', "
               "value: the canonical name). Spelling variants of one marker are the ones to fix.", "",
               ", ".join(f"{k} ×{v}" for k, v in top.items()) or "none", ""]

    # 6. samples -----------------------------------------------------------------------------
    md += ["## 6. Samples (graph and dev only)", ""]
    if cases is not None:
        pool = cases[cases["split"].isin(["graph", "dev"]) & cases["error"].isna()]
        by_case = {c: g for c, g in cmark.groupby("case_id")} if cmark is not None and len(cmark) else {}
        for cid in rng.sample(list(pool["case_id"]), min(args.n_samples, len(pool))):
            r = pool.set_index("case_id").loc[cid]
            mask = set(r["mask_sentences"]) if "mask_sentences" in r else set(r["diagnosis_sentences"])
            removed = list(r["diagnosis_sentences_removed"]) if "diagnosis_sentences_removed" in r else []
            dsents = [f"S{s}: {short(sent.get((cid, s)), 300)}" for s in sorted(mask)]
            vsents = [f"S{s}: {short(sent.get((cid, s)), 200)}" for s in removed]
            md += [f"### Case {cid}", "",
                   f"- Final diagnosis: **{short(r['final_diagnosis'], 200) or '—'}** "
                   f"(stated: {bool(r['diagnosis_stated'])}; basis: {short(r['diagnosis_basis']) or '—'}"
                   f" ← {short(r.get('diagnosis_basis_raw'), 60) or '—'})",
                   f"- Differentials: {', '.join(short(x, 60) for x in r['differential_diagnoses']) or '—'}",
                   f"- Primary site: {short(r['primary_site'], 80) or '—'}",
                   f"- Markers: {marker_list(by_case[cid]) if cid in by_case else 'none'}",
                   f"- Eligible for the benchmark: {bool(r.get('benchmark_eligible', r['diagnosis_stated']))}",
                   "- Masked in the benchmark:" if dsents else "- Masked in the benchmark: nothing",
                   *[f"  - {x}" for x in dsents],
                   *(["- Tagged by the model but left visible (evidence):", *[f"  - {x}" for x in vsents]]
                     if vsents else []), ""]
    if caps is not None:
        pool = caps[caps["split"].isin(["graph", "dev"]) & caps["error"].isna()].drop_duplicates("caption_key")
        by_file = {f: g for f, g in imark.groupby("file")} if imark is not None and len(imark) else {}
        for f in rng.sample(list(pool["file"]), min(args.n_samples, len(pool))):
            r = pool.set_index("file").loc[f]
            md += [f"### Caption {f}", "", f"> {short(caption_of.get(f), 600)}", "",
                   f"- Markers: {marker_list(by_file[f]) if f in by_file else 'none'}",
                   f"- Stains: {', '.join(map(str, r['stains'] if 'stains' in r else r['stains_mentioned'])) or '—'}; "
                   f"diagnosis: {short(r['diagnosis'], 100) or '—'}; site: {short(r['site'], 60) or '—'}; "
                   f"other modality: {bool(r['describes_other_modality'])}", ""]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out_path} ({len(md):,} lines)")


if __name__ == "__main__":
    main()
