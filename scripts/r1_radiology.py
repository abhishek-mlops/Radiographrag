#!/usr/bin/env python3
"""R1 pack from dev cases: one workbook per radiologist plus the images.
Stage A (images, age, sex) is done first; Stage B shows the full case text."""
import argparse, random, shutil
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

SPLIT = "data/interim/02_radiology_split_clean/case_split.parquet"
CASES = "data/interim/01_radiology/radiology_cases.parquet"
IMAGES = "data/interim/01_radiology/radiology_images.parquet"

def sheet(wb, name, header, rows, widths):
    ws = wb.create_sheet(name)
    ws.append(header)
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name="Arial", bold=c.row == 1)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if c.row > 1 and c.value == "":
                c.fill = PatternFill("solid", fgColor="FFF2CC")
    ws.freeze_panes = "B2"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--image-root", default="data/raw/multicare")
    p.add_argument("--out", default="R1_pack")
    a = p.parse_args()
    root, out = Path(a.image_root), Path(a.out)

    split = pd.read_parquet(SPLIT)
    dev = set(split.loc[split["split"] == "dev", "case_id"])
    img = pd.read_parquet(IMAGES)
    img = img[img.case_id.isin(dev) & (img.image_kind == "radiology")
              & (img.resolved_image_type == "radiology")]
    img = img[[(root / r).is_file() for r in img.relpath]]
    if img.empty:
        raise SystemExit(f"No dev radiology image files found under {root}. Check --image-root.")

    # Spread cases across image subtypes (CT, MRI, ...), one case per article
    rng = random.Random(a.seed)
    pools = {}
    for kind, g in img.groupby(img.image_subtype.fillna("unknown")):
        pools[kind] = sorted(set(g.case_id))
        rng.shuffle(pools[kind])
    picked, articles = [], set()
    while len(picked) < a.limit and any(pools.values()):
        for pool in pools.values():
            while pool and len(picked) < a.limit:
                cid = pool.pop()
                if cid.rsplit("_", 1)[0] not in articles:
                    picked.append(cid); articles.add(cid.rsplit("_", 1)[0])
                    break

    info = pd.read_parquet(CASES).set_index("case_id")
    stage_a, stage_b = [], []
    for cid in picked:
        files = []
        (out / "images" / cid).mkdir(parents=True, exist_ok=True)
        for n, rel in enumerate(sorted(img[img.case_id == cid].relpath), 1):
            name = f"{n:02d}{Path(rel).suffix}"  # neutral names, no captions
            shutil.copy(root / rel, out / "images" / cid / name)
            files.append(name)
        c = info.loc[cid]
        age = "" if pd.isna(c["age"]) else int(c["age"])
        sex = "" if pd.isna(c["gender"]) else c["gender"]
        stage_a.append([cid, f"{age} {sex}".strip() or "not stated",
                        f"images/{cid}/ ({len(files)} files)", "", "", ""])
        stage_b.append([cid, c["case_text"][:32000], "", "", ""])

    for k in (1, 2):
        wb = Workbook(); wb.remove(wb.active)
        sheet(wb, "Instructions", ["Fill the yellow cells. Work alone."], [
            ["1. Stage A: view the images. Write the signs you see and your likely diagnosis."],
            ["2. Then open Stage B: copy the confirmed diagnosis from the text and say if imaging supports it."],
            ["Example sign: MRI | T2 | hyperintense | liver"],
            ["3. Rubric: correct the draft definitions of same / related / other."]], [100])
        sheet(wb, "Stage A", ["Case ID", "Age and sex", "Images", "Signs seen",
                              "Your diagnosis", "Image problem (not radiology, text shows answer)"],
              stage_a, [18, 14, 28, 50, 32, 30])
        sheet(wb, "Stage B", ["Case ID", "Full case text", "Confirmed diagnosis",
                              "Imaging can support it? (yes/partly/no)", "Comment"],
              stage_b, [18, 90, 30, 22, 30])
        sheet(wb, "Rubric", ["Grade", "Draft definition", "Your correction"], [
            ["same", "Same disease, including synonyms", ""],
            ["related", "Same disease family, or a broader or narrower term", ""],
            ["other", "A different disease", ""]], [12, 55, 55])
        wb.save(out / f"R1_reviewer{k}.xlsx")
    print(f"{len(picked)} cases written to {out}/")

if __name__ == "__main__":
    main()