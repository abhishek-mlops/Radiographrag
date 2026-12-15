#!/usr/bin/env python3
"""Audit the step-1 tiers before trusting them.

Prints where the fidelity check's mismatches go, which caption phrases put
images into tier B, and builds a review sheet of sampled images per tier.

    python3.10 tools/audit_tiers.py --multicare-dir data/raw/multicare \
        --out-dir data/interim/01_audit --per-tier 40 --n-jobs 8

Open <out-dir>/review_sheet.html in a browser (it embeds the images, so you can
copy that one file to your laptop). Fill the 'verdict' column of
<out-dir>/review_sample.csv with
    y  microscopy or cytology image (any stain)
    g  gross specimen photograph
    n  not pathology
    ?  unsure
and send it back; that gives a precision estimate per tier.
"""
import argparse
import base64
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag import multicare_schema as S  # noqa: E402
from pathographrag.caption_labels import default_relabeler  # noqa: E402
from pathographrag.ingest import classify_images, load_images  # noqa: E402

TIERS = [S.TIER_AGREE, S.TIER_GT_ONLY, S.TIER_ML_UNLABELLED, S.TIER_ML_CONFLICT]


def joined(types):
    return "+".join(types) if len(types) else "none"


def pathology_phrases(rl, caption):
    """Phrases in the caption whose labels imply pathology."""
    out = []
    for phrase, labs in rl.matches(caption):
        types, _ = rl.types_and_stains(labs)
        if "pathology" in types:
            out.append(phrase)
    return out


def all_phrases(rl, caption):
    return [f"{p} -> {','.join(l)}" for p, l in rl.matches(caption) if not l[0].startswith("_")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--multicare-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--per-tier", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    rl = default_relabeler()

    imgs = classify_images(load_images(args.multicare_dir), n_jobs=args.n_jobs)
    report = {}

    # 1. fidelity mismatches ------------------------------------------------------
    have = imgs[imgs["released_caption_image_types"].map(len) > 0].copy()
    have["released"] = have["released_caption_image_types"].map(joined)
    have["recovered"] = have["caption_raw_image_types"].map(joined)
    conf = have.groupby(["released", "recovered"]).size().rename("images").reset_index()
    conf = conf.sort_values("images", ascending=False)
    conf.to_csv(out / "fidelity_confusion.csv", index=False)
    mism = conf[conf["released"] != conf["recovered"]]
    found_nothing = int(mism.loc[mism["recovered"] == "none", "images"].sum())
    differs = int(mism.loc[mism["recovered"] != "none", "images"].sum())
    path_rel = have[have["released"].str.contains("pathology")]
    path_lost = int((~path_rel["recovered"].str.contains("pathology")).sum())
    path_rec = have[have["recovered"].str.contains("pathology")]
    path_gained = int((~path_rec["released"].str.contains("pathology")).sum())
    report["fidelity"] = {
        "images_compared": int(len(have)),
        "exact_match": int(len(have) - found_nothing - differs),
        "recovered_found_nothing": found_nothing,
        "recovered_different_type": differs,
        "released_pathology": int(len(path_rel)),
        "released_pathology_not_recovered_as_pathology": path_lost,
        "recovered_pathology_where_released_says_other": path_gained,
        "top_mismatches": mism.head(15).to_dict("records"),
    }
    # example captions for the mismatches that matter for pathology
    gained = path_rec[~path_rec["released"].str.contains("pathology")]
    ex = gained.sample(min(15, len(gained)), random_state=args.seed) if len(gained) else gained
    report["examples_recovered_pathology_where_released_says_other"] = [
        {"file": r.file, "released": r.released, "recovered": r.recovered,
         "phrases": pathology_phrases(rl, r.caption), "caption": str(r.caption)[:300]}
        for r in ex.itertuples()
    ]

    # 2. tier B triggers ------------------------------------------------------------
    b = imgs[imgs["tier"] == S.TIER_GT_ONLY].copy()
    b["phrases"] = b["caption"].map(lambda c: pathology_phrases(rl, c))
    trig = Counter(p for ps in b["phrases"] for p in set(ps))
    only = Counter(ps[0] for ps in b["phrases"] if len(set(ps)) == 1)
    pd.DataFrame(
        [{"phrase": p, "tier_b_images": n, "only_pathology_phrase_in_caption": only.get(p, 0)} for p, n in trig.most_common()]
    ).to_csv(out / "tier_b_trigger_phrases.csv", index=False)
    report["tier_b"] = {
        "images": int(len(b)),
        "ml_image_type": {str(k): int(v) for k, v in b["ml_image_type"].fillna("missing").value_counts().items()},
        "caption_evidence": {str(k): int(v) for k, v in b["caption_evidence"].value_counts().items()},
        "mixed_types": int(b["caption_mixed_types"].sum()),
        "with_a_stain_in_caption": int((b["stains_caption"].map(len) > 0).sum()),
        "top_trigger_phrases": [{"phrase": p, "images": n, "only_phrase": only.get(p, 0)} for p, n in trig.most_common(25)],
    }
    report["tier_d"] = {
        "images": int((imgs["tier"] == S.TIER_ML_CONFLICT).sum()),
        "caption_types": {str(k): int(v) for k, v in imgs.loc[imgs["tier"] == S.TIER_ML_CONFLICT, "caption_image_types"]
                          .map(joined).value_counts().items()},
    }
    report["tier_c"] = {
        "images": int((imgs["tier"] == S.TIER_ML_UNLABELLED).sum()),
        "stain_from_ml": {str(k): int(v) for k, v in imgs.loc[imgs["tier"] == S.TIER_ML_UNLABELLED, "stain_primary"]
                          .value_counts().items()},
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. review sample ----------------------------------------------------------------
    rng = random.Random(args.seed)
    rows = []
    for tier in TIERS:
        pool = imgs[imgs["tier"] == tier]
        idx = rng.sample(list(pool.index), min(args.per_tier, len(pool)))
        for i in idx:
            r = imgs.loc[i]
            rows.append({
                "tier": tier, "file": r["file"], "path": str((args.multicare_dir / r["relpath"]).resolve()),
                "case_id": r["case_id"], "ml_image_type": r["ml_image_type"],
                "caption_types": joined(r["caption_image_types"]), "caption_evidence": r["caption_evidence"],
                "stain": r["stain_primary"], "matched_phrases": " | ".join(all_phrases(rl, r["caption"])),
                "caption": r["caption"], "verdict": "", "notes": "",
            })
    sample = pd.DataFrame(rows)
    sample.to_csv(out / "review_sample.csv", index=False)
    write_sheet(sample, out / "review_sheet.html")

    # console summary ----------------------------------------------------------------
    f = report["fidelity"]
    print(f"Fidelity: {f['exact_match']:,} of {f['images_compared']:,} exact; recovered nothing for "
          f"{f['recovered_found_nothing']:,}; different type for {f['recovered_different_type']:,}.")
    print(f"  Released pathology not recovered as pathology: {f['released_pathology_not_recovered_as_pathology']:,} "
          f"of {f['released_pathology']:,}")
    print(f"  Recovered pathology where released says another type: {f['recovered_pathology_where_released_says_other']:,}")
    print("  Top mismatches (released -> recovered):")
    for m in f["top_mismatches"][:10]:
        print(f"    {m['released']:>20} -> {m['recovered']:<28} {m['images']:,}")
    tb = report["tier_b"]
    print(f"Tier B: {tb['images']:,} images; ML says {tb['ml_image_type']}; "
          f"{tb['with_a_stain_in_caption']:,} name a stain; {tb['mixed_types']:,} captions also name another type.")
    print("  Top trigger phrases (images, of which it is the only pathology phrase):")
    for t in tb["top_trigger_phrases"][:15]:
        print(f"    {t['phrase']:<30} {t['images']:>6,} {t['only_phrase']:>6,}")
    print(f"Tier D caption types: {report['tier_d']['caption_types']}")
    print(f"Wrote {out / 'audit.json'}, {out / 'review_sample.csv'} and {out / 'review_sheet.html'}")


def write_sheet(sample: pd.DataFrame, path: Path) -> None:
    cards = []
    for i, r in enumerate(sample.itertuples(), 1):
        p = Path(r.path)
        if p.exists():
            data = base64.b64encode(p.read_bytes()).decode()
            img = f'<img src="data:image/webp;base64,{data}" alt="">'
        else:
            img = '<div class="missing">image file not found</div>'
        cards.append(f"""<figure>{img}<figcaption>
<b>#{i} {html.escape(r.tier)}</b> · ML: {html.escape(str(r.ml_image_type))} · caption: {html.escape(r.caption_types)}
({html.escape(r.caption_evidence)}) · stain: {html.escape(str(r.stain))}<br>
<span class="cap">{html.escape(str(r.caption))}</span><br>
<span class="ph">{html.escape(r.matched_phrases)}</span><br><span class="f">{html.escape(r.file)}</span>
</figcaption></figure>""")
    path.write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Tier review</title>
<style>
body{{font:14px/1.4 system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}}
figure{{margin:0;background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}}
img{{width:100%;height:240px;object-fit:contain;background:#eee;border-radius:4px}}
.missing{{height:240px;display:grid;place-items:center;background:#eee}}
.cap{{color:#333}} .ph{{color:#666;font-size:12px}} .f{{color:#999;font-size:11px;word-break:break-all}}
@media (prefers-color-scheme:dark){{body{{background:#161616;color:#ddd}}figure{{background:#222;border-color:#333}}
.cap{{color:#ccc}}.missing,img{{background:#2a2a2a}}}}
</style></head><body><h1>Step 1 tier review</h1>
<p>Numbers match the rows of review_sample.csv. Verdict column: <b>y</b> microscopy or cytology image (any stain),
<b>g</b> gross specimen photograph, <b>n</b> not pathology, <b>?</b> unsure.</p>
<main>{''.join(cards)}</main></body></html>""", encoding="utf-8")


if __name__ == "__main__":
    main()
