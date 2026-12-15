#!/usr/bin/env python3
"""A blind Excel sheet for checking the answer scorers by hand, drawn from step 11's answers.

`build` draws an equal share of answers from each model (per automatic grade, one answer per question,
answers from every condition, empty answers left out), shuffles them, gives them new ids and writes:

    <out>.xlsx       the sheet to fill (a Review tab with a drop-down for `human`, and an Instructions tab)
    <out>.csv        the same rows as CSV, `human` empty
    <out>_key.csv    model, condition and the rules' grade per review id: do not open it before you finish

From step 11's answers files (the gold MeSH headings come from the benchmark, as in 12_judge.py, so the
judge's cached grades match these pairs):

    python3.10 tools/answer_review_sheet.py build --benchmark-dir data/benchmark_v1 \
        --answers 14b=data/interim/11_answers_test/answers_test.parquet \
        --answers 72b=data/interim/11_answers_72b_test/answers_test.parquet \
        --per-level 10 --out data/interim/12_review_test/review_answers_test

or from the blind sheets step 11 writes with --review-n (review_answers_<split>.csv and its _key file):
--sheet 14b=data/interim/11_answers/review_answers_dev.csv, repeatable, in place of --answers.

`collect` reads the filled workbook back into the CSV that 12_judge.py --validate and
10d_check_scorer.py read:

    python3.10 tools/answer_review_sheet.py collect data/interim/12_review_test/review_answers_test.xlsx \
        --out data/interim/12_review_test/review_answers_test_filled.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LEVELS = ("same", "related", "other")
AUTO = {2: "same", 1: "related", 0: "other"}
COLUMNS = ["review_id", "question_id", "gold_diagnosis", "gold_mesh", "answer", "answer_mesh", "human", "notes"]
POOL = ["question_id", "gold_diagnosis", "gold_mesh", "answer", "answer_mesh", "condition", "auto", "rule"]
WIDTHS = {"review_id": 10, "question_id": 17, "gold_diagnosis": 42, "gold_mesh": 34, "answer": 42, "answer_mesh": 34,
          "human": 12, "notes": 32}
RUBRIC = [
    ("same", "You would mark the answer correct. Synonyms, abbreviations and old or new names count (temporal "
             "arteritis for giant cell arteritis). So do extra details that do not contradict the reference (grade, "
             "site, stage), a more specific form of a broad reference (follicular lymphoma for B-cell lymphoma), the "
             "reference with minor details left out, an infection named by its organism (Candida infection for "
             "candidiasis), and the main disease of a combined reference."),
    ("related", "Partly right or close. A meaningful broader category (B-cell lymphoma for follicular lymphoma), a "
                "different subtype of the right disease, a sibling you would weigh in the same differential "
                "(rhabdomyosarcoma for rhabdomyoma), extra detail that contradicts the reference (another grade, "
                "behaviour or invasion; for a carcinoma, another organ of origin), a hedge between two diseases one of "
                "which is right, or only the minor part of a combined reference."),
    ("other", "Wrong. A different disease (dermatofibroma for keloid), a generic answer (tumour, malignant neoplasm, "
              "inflammation, infection), a hedge between two wrong diseases, or a condition linked to the reference "
              "without being it (its cause, complication or background disease: gallstones for gallbladder carcinoma)."),
]


def key_path(sheet: Path) -> Path:
    return sheet.with_name(f"{sheet.stem}_key.csv")


def pool_from_sheet(path: Path) -> pd.DataFrame:
    """A step 11 review sheet with its key (already in random order)."""
    s = pd.read_csv(path, encoding="utf-8-sig")
    k = pd.read_csv(key_path(path), encoding="utf-8-sig")
    return s.merge(k[["review_id", "condition", "auto", "rule"]], on="review_id", how="left",
                   validate="one_to_one")[POOL]


def gold_mesh_of(benchmark_dir: Path) -> dict[str, tuple[str, str]]:
    """case_id -> (final diagnosis, its MeSH headings), spelled as 12_judge.py spells them."""
    out = {}
    for f in sorted(benchmark_dir.glob("benchmark_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["case_id"]] = (r["gold"]["final_diagnosis"], "; ".join(
                    x.get("mesh_name") or "(not linked)" for x in r["gold"].get("concepts") or []))
    return out


def pool_from_answers(path: Path, gold: dict[str, tuple[str, str]], seed: int) -> pd.DataFrame:
    """Every non-empty answer of a step 11 answers file, in a random order."""
    a = pd.read_parquet(path)
    a = a[a["diagnosis"].fillna("").astype(str).str.strip().str.len().gt(0)]
    missing = set(a["case_id"]) - set(gold)
    if missing:
        raise SystemExit(f"{path}: {len(missing)} questions not in the benchmark, e.g. {sorted(missing)[0]}")
    mesh = a["diagnosis_mesh"].fillna("").astype(str) if "diagnosis_mesh" in a else pd.Series("", index=a.index)
    p = pd.DataFrame({"question_id": a["case_id"], "gold_diagnosis": a["case_id"].map(lambda c: gold[c][0]),
                      "gold_mesh": a["case_id"].map(lambda c: gold[c][1]), "answer": a["diagnosis"],
                      "answer_mesh": mesh.replace("", "(not linked)"), "condition": a["condition"],
                      "auto": a["level"].map(AUTO), "rule": a["rule"].fillna("")})
    return p.sample(frac=1, random_state=seed).reset_index(drop=True)


def draw(pools: dict[str, pd.DataFrame], per_level: int, seed: int, prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Equal shares per model and automatic grade, one answer per question; new ids in a fresh random order."""
    rows, used, short = [], set(), []
    for lv in LEVELS:
        for label, pool in pools.items():
            got = 0
            for r in pool[pool["auto"] == lv].itertuples(index=False):
                if got >= per_level:
                    break
                if r.question_id not in used:
                    rows.append({**r._asdict(), "model": label})
                    used.add(r.question_id)
                    got += 1
            if got < per_level:
                short.append(f"{label} {lv}: {got} of {per_level}")
    if short:
        print("note: fewer answers than asked for " + "; ".join(short))
    pick = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    pick["review_id"] = [f"{prefix}{i + 1:03d}" for i in range(len(pick))]
    sheet = pick.assign(human="", notes="")[COLUMNS]
    key = pick[["review_id", "model", "condition", "auto", "rule"]]
    return sheet, key


def write_xlsx(sheet: pd.DataFrame, path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    head_fill, input_fill = PatternFill("solid", fgColor="D9E1F2"), PatternFill("solid", fgColor="FFFF00")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    top = Alignment(vertical="top", wrap_text=True)
    n = len(sheet)
    last = n + 1
    hcol = "G"                                     # the `human` column; COLUMNS fixes the order
    assert COLUMNS.index("human") == 6

    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    rv = wb.create_sheet("Review")

    rv.append(COLUMNS)
    for r in sheet.itertuples(index=False):
        rv.append(["" if pd.isna(v) else v for v in r])
    for j, col in enumerate(COLUMNS, 1):
        letter = rv.cell(1, j).column_letter
        rv.column_dimensions[letter].width = WIDTHS[col]
        for i in range(1, last + 1):
            c = rv.cell(i, j)
            c.font, c.alignment, c.border = (bold if i == 1 else font), top, box
            if i > 1 and isinstance(c.value, str) and c.value.startswith("="):
                c.data_type = "s"                      # text, not a formula
            if i == 1:
                c.fill = head_fill
            elif col == "human":
                c.fill = input_fill
    rv.freeze_panes = "C2"
    rv.auto_filter.ref = f"A1:H{last}"
    dv = DataValidation(type="list", formula1='"same,related,other"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Grade", error="Choose same, related or other.",
                        promptTitle="Grade", prompt="same, related or other", showInputMessage=True)
    rv.add_data_validation(dv)
    dv.add(f"{hcol}2:{hcol}{last}")

    ins.column_dimensions["A"].width = 24
    ins.column_dimensions["B"].width = 100
    lines = [
        ("Blind check of the answer scorers (test split)", None),
        ("", None),
        ("What to do", f"On the Review tab, set 'human' (yellow column G) for each of the {n} rows to same, related or "
                       "other, using the drop-down. 'notes' (column H) is optional: a few words when a row was hard."),
        ("What you see", "Only the reference (gold) diagnosis and the model's answer, each with the MeSH heading it was "
                         "linked to. The MeSH links can be wrong: grade the names. Rows from both models and all "
                         "conditions are mixed; the model and condition are in the _key file. Do not open it until you "
                         "have finished."),
        ("Rule of thumb", "Mark it as you would mark a resident's answer against the final diagnosis. When torn between "
                          "two grades, choose the lower one. Two names joined by a slash are one answer."),
        ("", None),
        ("Grades", None),
        *RUBRIC,
        ("", None),
        ("Example (not one of the rows)", None),
        ("reference", "giant cell arteritis"),
        ("answer", "temporal arteritis"),
        ("human", "same  (an older name for the same disease)"),
        ("", None),
        ("Progress", None),
        ("Rows graded", f'=COUNTIF(Review!{hcol}2:{hcol}{last},"same")+COUNTIF(Review!{hcol}2:{hcol}{last},"related")'
                        f'+COUNTIF(Review!{hcol}2:{hcol}{last},"other")'),
        ("Rows to go", None),                       # a formula on the row above, set below
        ("", None),
        ("When done", "Save the workbook (keep it as .xlsx) and send it back."),
    ]
    for a, b in lines:
        ins.append([a, b])
    graded_row = next(i for i, (a, _) in enumerate(lines, 1) if a == "Rows graded")
    ins.cell(graded_row + 1, 2).value = f"={n}-B{graded_row}"
    for row in ins.iter_rows(min_row=1, max_row=len(lines), max_col=2):
        for c in row:
            c.font, c.alignment = (bold if c.column == 1 else font), top
    ins["A1"].font = Font(name="Arial", size=13, bold=True)
    ins["A1"].alignment = Alignment(vertical="top")
    for ws in (ins, rv):                          # prints across one page width
        ws.page_setup.orientation = "landscape"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    for i in (graded_row, graded_row + 1):
        ins.cell(i, 2).number_format = "0"
        ins.cell(i, 2).alignment = Alignment(horizontal="left")
    wb.active = 0
    wb.save(path)


def collect(xlsx: Path) -> pd.DataFrame:
    s = pd.read_excel(xlsx, sheet_name="Review", dtype=str).fillna("")
    missing = [c for c in COLUMNS if c not in s.columns]
    if missing:
        raise SystemExit(f"{xlsx}: the Review tab lacks {', '.join(missing)}")
    s["human"] = s["human"].str.strip().str.lower()
    bad = s[~s["human"].isin(LEVELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows without same, related or other: {', '.join(bad['review_id'].head(10))}")
    return s[COLUMNS]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--answers", action="append", default=[], help="label=answers_<split>.parquet (step 11; repeatable)")
    b.add_argument("--benchmark-dir", type=Path, help="For --answers: the benchmark (gold MeSH headings)")
    b.add_argument("--sheet", action="append", default=[], help="label=review_answers_<split>.csv (step 11; repeatable)")
    b.add_argument("--per-level", type=int, default=10, help="Answers per model and automatic grade")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--prefix", default="T", help="Prefix of the new review ids")
    b.add_argument("--out", required=True, type=Path, help="Output path without extension")
    c = sub.add_parser("collect")
    c.add_argument("xlsx", type=Path)
    c.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    if args.cmd == "build":
        if bool(args.answers) == bool(args.sheet):
            raise SystemExit("give --answers (with --benchmark-dir) or --sheet")
        pools = {}
        if args.answers:
            if args.benchmark_dir is None:
                raise SystemExit("--answers needs --benchmark-dir")
            gold = gold_mesh_of(args.benchmark_dir)
            for i, spec in enumerate(args.answers):
                label, path = spec.split("=", 1)
                pools[label] = pool_from_answers(Path(path), gold, args.seed + i)
        for spec in args.sheet:
            label, path = spec.split("=", 1)
            pools[label] = pool_from_sheet(Path(path))
        sheet, key = draw(pools, args.per_level, args.seed, args.prefix)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sheet.to_csv(args.out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        key.to_csv(args.out.with_name(f"{args.out.name}_key.csv"), index=False, encoding="utf-8-sig")
        try:
            write_xlsx(sheet, args.out.with_suffix(".xlsx"))
            print(f"wrote {args.out.with_suffix('.xlsx')}")
        except ImportError:
            print(f"openpyxl is not installed, so no .xlsx: fill {args.out.with_suffix('.csv')} instead, or install "
                  "openpyxl (python3.10 -m pip install --user openpyxl) and run this again")
        print(f"{len(sheet)} answers: " + ", ".join(f"{m} {n}" for m, n in key["model"].value_counts().items())
              + "; by rules: " + ", ".join(f"{lv} {n}" for lv, n in key["auto"].value_counts().items()))
    else:
        s = collect(args.xlsx)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"{len(s)} rows: " + ", ".join(f"{lv} {n}" for lv, n in s["human"].value_counts().items()))


if __name__ == "__main__":
    main()
