#!/usr/bin/env python3
"""Score the step-1 selection against manual verdicts, and run the blinded check.

1) Scorecard against the reviewed sample, plus a fresh blinded sheet:

    python3.10 tools/evaluate_selection.py \
        --review review_sample_1.csv \
        --selection-dir data/interim/01_pathology \
        --multicare-dir data/raw/multicare \
        --out-dir data/interim/01_eval

   Prints precision (kept images that are pathology) and recall (reviewed
   micrographs that were kept), lists every disagreement in disagreements.html,
   and writes blind_review.html / blind_review.csv: images the selection kept
   and images the image check dropped, shuffled, with no labels shown. Do not
   open blind_key.csv until the sheet is filled.

2) Score the filled blinded sheet:

    python3.10 tools/evaluate_selection.py \
        --score-blind data/interim/01_eval/blind_review_filled.csv \
        --blind-key data/interim/01_eval/blind_key.csv

Verdict codes: y micrograph, g gross specimen, n not pathology, ? unsure.
"""
import argparse
import base64
import html
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

TARGET = 0.95


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt(k: int, n: int) -> str:
    if n == 0:
        return "n/a (none)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% (95% CI {100 * lo:.0f}-{100 * hi:.0f}%)"


def norm_verdict(v) -> str:
    v = str(v).strip().lower()
    return v if v in {"y", "g", "n", "?"} else ""


def load_selection(sel_dir: Path):
    kept = pd.read_parquet(sel_dir / "pathology_images.parquet").assign(decision="kept", exclusion_reason=None)
    excl = pd.read_parquet(sel_dir / "excluded_images.parquet").assign(decision="dropped")
    stats = json.loads((sel_dir / "stats.json").read_text())
    if stats.get("pilot"):
        print("WARNING: this selection is a pilot sample; run step 1 without --pilot-articles "
              "so every reviewed image has a decision.")
    cols = ["file", "relpath", "case_id", "tier", "decision", "exclusion_reason", "image_kind", "p_micrograph",
            "p_gross", "caption", "stain_primary"]
    dec = pd.concat([kept[cols], excl[cols]], ignore_index=True).drop_duplicates("file")
    return dec, stats


def image_tag(path: Path) -> str:
    if path.exists():
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img src="data:image/webp;base64,{data}" alt="">'
    return '<div class="missing">image file not found</div>'


def write_html(path: Path, title: str, intro: str, cards: list[str]) -> None:
    path.write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>
body{{font:14px/1.4 system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}}
figure{{margin:0;background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}}
img{{width:100%;height:260px;object-fit:contain;background:#eee;border-radius:4px}}
.missing{{height:260px;display:grid;place-items:center;background:#eee}}
.id{{font-size:18px;font-weight:600}} .small{{color:#666;font-size:12px}}
@media (prefers-color-scheme:dark){{body{{background:#161616;color:#ddd}}figure{{background:#222;border-color:#333}}
.missing,img{{background:#2a2a2a}}.small{{color:#aaa}}}}
</style></head><body><h1>{html.escape(title)}</h1><p>{intro}</p><main>{''.join(cards)}</main></body></html>""",
                    encoding="utf-8")


def scorecard(args) -> None:
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    dec, stats = load_selection(args.selection_dir)
    keep_gross = bool((stats.get("image_check") or {}).get("keep_gross", True))
    rev = pd.read_csv(args.review, dtype=str, keep_default_na=False)
    rev["v"] = rev["verdict"].map(norm_verdict)
    m = rev.merge(dec, on="file", how="left", suffixes=("_review", ""))
    unmatched = m["decision"].isna()
    if unmatched.any():
        print(f"{int(unmatched.sum())} reviewed images are not in the selection outputs (treated as not candidates).")
    m = m[~unmatched & (m["v"] != "")].copy()
    if "tier_review" in m.columns:
        m["tier"] = m["tier"].fillna(m["tier_review"])
    good = {"y", "g"} if keep_gross else {"y"}
    m["correct_if_kept"] = m["v"].isin(good)
    kept = m[m["decision"] == "kept"]

    lines = ["# Selection scorecard against the manual review", ""]
    lines.append(f"Image check enabled: {(stats.get('image_check') or {}).get('enabled', False)}; "
                 f"gross specimens count as correct: {keep_gross}.")
    prec_k, prec_n = int(kept["correct_if_kept"].sum()), len(kept)
    rec_k, rec_n = int(((m["v"] == "y") & (m["decision"] == "kept")).sum()), int((m["v"] == "y").sum())
    rem_k, rem_n = int(((m["v"] == "n") & (m["decision"] == "dropped")).sum()), int((m["v"] == "n").sum())
    gk, gn = int(((m["v"] == "g") & (m["decision"] == "kept")).sum()), int((m["v"] == "g").sum())
    lines += [
        "", "## On the reviewed sample (unweighted)", "",
        f"- Precision, kept images that are {'micrographs or gross' if keep_gross else 'micrographs'}: {fmt(prec_k, prec_n)}",
        f"- Recall, reviewed micrographs kept: {fmt(rec_k, rec_n)}",
        f"- Not-pathology images removed: {fmt(rem_k, rem_n)}",
        f"- Gross specimens kept: {gk}/{gn}",
        f"- Unsure (?) verdicts: {int((m['v'] == '?').sum())}",
    ]

    # weighted to the full candidate population (the review sampled 40 per tier)
    sizes = stats.get("candidates_by_tier", {})
    w_kept = w_good = w_y = w_y_kept = 0.0
    tier_rows = []
    for tier, g in m.groupby("tier"):
        w = sizes.get(tier, 0) / len(g) if len(g) else 0
        gk_ = g[g["decision"] == "kept"]
        w_kept += w * len(gk_)
        w_good += w * gk_["correct_if_kept"].sum()
        w_y += w * (g["v"] == "y").sum()
        w_y_kept += w * ((g["v"] == "y") & (g["decision"] == "kept")).sum()
        tier_rows.append(
            f"| {tier} | {len(g)} | {len(gk_)} | {int(gk_['correct_if_kept'].sum())} | "
            f"{int(((g['v'] == 'y') & (g['decision'] == 'kept')).sum())}/{int((g['v'] == 'y').sum())} | "
            f"{int(((g['v'] == 'n') & (g['decision'] == 'dropped')).sum())}/{int((g['v'] == 'n').sum())} |"
        )
    lines += ["", "## By tier", "",
              "| Tier | Reviewed | Kept | Kept and correct | Micrographs kept | Not-pathology removed |",
              "| --- | ---: | ---: | ---: | ---: | ---: |", *tier_rows]
    if w_kept and w_y:
        lines += ["", "## Estimated for all candidates (weighted by tier size)", "",
                  f"- Precision: {100 * w_good / w_kept:.1f}%",
                  f"- Recall of micrographs: {100 * w_y_kept / w_y:.1f}%",
                  "- No confidence interval: the tiers were sampled at different rates. The blinded check below "
                  "gives the figure to report."]

    # disagreements
    missed = m[(m["v"] == "y") & (m["decision"] == "dropped")]
    if keep_gross:
        missed = pd.concat([missed, m[(m["v"] == "g") & (m["decision"] == "dropped")]])
    false_keep = m[(m["v"] == "n") & (m["decision"] == "kept")]
    unsure = m[m["v"] == "?"]
    dis = pd.concat([missed.assign(problem="pathology dropped"), false_keep.assign(problem="not pathology kept"),
                     unsure.assign(problem="unsure verdict")])
    dis_cols = ["problem", "file", "tier", "decision", "exclusion_reason", "image_kind", "p_micrograph", "p_gross",
                "v", "notes", "caption"]
    dis[dis_cols].to_csv(out / "disagreements.csv", index=False)
    cards = []
    for r in dis.itertuples():
        cards.append(f"""<figure>{image_tag(args.multicare_dir / r.relpath)}<figcaption>
<b>{html.escape(r.problem)}</b> · {html.escape(str(r.tier))} · {html.escape(r.decision)}
{('(' + html.escape(str(r.exclusion_reason)) + ')') if isinstance(r.exclusion_reason, str) else ''}<br>
image kind: {html.escape(str(r.image_kind))} · p(micrograph) {float(r.p_micrograph or 0):.2f} · p(gross) {float(r.p_gross or 0):.2f}<br>
your verdict: <b>{html.escape(r.v)}</b> {html.escape(str(r.notes))}<br>
<span class="small">{html.escape(str(r.caption))}</span></figcaption></figure>""")
    write_html(out / "disagreements.html", "Selection disagreements",
               f"{len(missed)} pathology images dropped, {len(false_keep)} non-pathology images kept, "
               f"{len(unsure)} unsure.", cards)
    lines += ["", f"Disagreements: {len(missed)} pathology dropped, {len(false_keep)} not-pathology kept "
              f"(see disagreements.html)."]

    # blinded sheet
    reviewed = set(rev["file"])
    pool_kept = dec[(dec["decision"] == "kept") & ~dec["file"].isin(reviewed)]
    pool_drop = dec[(dec["decision"] == "dropped") & ~dec["file"].isin(reviewed)
                    & dec["exclusion_reason"].fillna("").str.match(r"image_check:|gross_specimen")]
    rng = random.Random(args.seed)
    pick_k = pool_kept.loc[rng.sample(list(pool_kept.index), min(args.blind_kept, len(pool_kept)))]
    pick_d = pool_drop.loc[rng.sample(list(pool_drop.index), min(args.blind_dropped, len(pool_drop)))]
    blind = pd.concat([pick_k, pick_d]).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    blind["review_id"] = [f"R{i:03d}" for i in range(1, len(blind) + 1)]
    blind[["review_id"]].assign(verdict="", notes="").to_csv(out / "blind_review.csv", index=False)
    blind[["review_id", "file", "relpath", "decision", "tier", "image_kind", "exclusion_reason"]].to_csv(
        out / "blind_key.csv", index=False)
    (out / "blind_meta.json").write_text(json.dumps({
        "kept_total": int((dec["decision"] == "kept").sum()), "kept_pool": int(len(pool_kept)),
        "image_dropped_pool": int(len(pool_drop)), "keep_gross": keep_gross, "seed": args.seed,
    }, indent=2), encoding="utf-8")
    cards = [f"""<figure>{image_tag(args.multicare_dir / r.relpath)}<figcaption><span class="id">{r.review_id}</span>
</figcaption></figure>""" for r in blind.itertuples()]
    write_html(out / "blind_review.html", "Blinded image review",
               "Fill the verdict column of blind_review.csv for each ID: <b>y</b> microscopy or cytology image, "
               "<b>g</b> gross specimen photograph, <b>n</b> not pathology, <b>?</b> unsure. "
               "Judge the image only.", cards)
    lines += ["", f"Blinded sheet: {len(pick_k)} kept + {len(pick_d)} dropped images, shuffled "
              f"(blind_review.html, blind_review.csv)."]

    text = "\n".join(lines) + "\n"
    (out / "scorecard.md").write_text(text, encoding="utf-8")
    print(text)
    ok_p = prec_n and prec_k / prec_n >= TARGET
    ok_r = rec_n and rec_k / rec_n >= TARGET
    print(f"Targets on the reviewed sample: precision >= 95% {'MET' if ok_p else 'NOT MET'}; "
          f"recall >= 95% {'MET' if ok_r else 'NOT MET'}.")


def score_blind(args) -> None:
    filled = pd.read_csv(args.score_blind, dtype=str, keep_default_na=False)
    key = pd.read_csv(args.blind_key, dtype=str, keep_default_na=False)
    meta_path = Path(args.blind_key).with_name("blind_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"keep_gross": True}
    m = key.merge(filled[["review_id", "verdict", "notes"]], on="review_id", how="left")
    m["v"] = m["verdict"].map(norm_verdict)
    blank = int((m["v"] == "").sum())
    if blank:
        print(f"{blank} rows have no valid verdict and are left out.")
    m = m[m["v"] != ""]
    good = {"y", "g"} if meta.get("keep_gross", True) else {"y"}
    k = m[m["decision"] == "kept"]
    d = m[m["decision"] == "dropped"]
    pk, pn = int(k["v"].isin(good).sum()), len(k)
    dk, dn = int(d["v"].isin(good).sum()), len(d)
    print("Blinded check")
    print(f"  Kept images that are pathology: {fmt(pk, pn)}")
    print(f"  Image-check drops that were pathology: {fmt(dk, dn)}")
    if pn and meta.get("kept_total"):
        print(f"  So of ~{meta['kept_total']:,} kept images, about {meta['kept_total'] * (1 - pk / pn):,.0f} are not pathology.")
    if dn and meta.get("image_dropped_pool"):
        print(f"  And of ~{meta['image_dropped_pool']:,} images the image check dropped, about "
              f"{meta['image_dropped_pool'] * dk / dn:,.0f} are pathology.")
    print(f"  Verdict mix (kept): {k['v'].value_counts().to_dict()}; (dropped): {d['v'].value_counts().to_dict()}")
    passed = pn and pk / pn >= TARGET and (dn == 0 or dk / dn <= 0.05)
    print("PASS" if passed else "NOT YET: send the filled sheet and key back for a look at the misses.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", type=Path)
    ap.add_argument("--selection-dir", type=Path)
    ap.add_argument("--multicare-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--blind-kept", type=int, default=60)
    ap.add_argument("--blind-dropped", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--score-blind", type=Path, help="Filled blind_review.csv")
    ap.add_argument("--blind-key", type=Path, help="blind_key.csv written with the blinded sheet")
    args = ap.parse_args()
    if args.score_blind:
        if not args.blind_key:
            ap.error("--score-blind needs --blind-key")
        score_blind(args)
    else:
        missing = [n for n in ("review", "selection_dir", "multicare_dir", "out_dir") if getattr(args, n) is None]
        if missing:
            ap.error("missing " + ", ".join("--" + n.replace("_", "-") for n in missing))
        scorecard(args)


if __name__ == "__main__":
    sys.exit(main())
