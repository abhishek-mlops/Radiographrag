import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("openpyxl")
spec = importlib.util.spec_from_file_location(
    "answer_review_sheet", Path(__file__).resolve().parents[1] / "tools" / "answer_review_sheet.py")
ars = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ars)


def fake_sheet(tmp, label, offset):
    """60 answers, 20 per automatic grade; questions overlap between the two models."""
    lv = ["same", "related", "other"] * 20
    q = [f"PMC{(i + offset) % 70:05d}_01" for i in range(60)]
    s = pd.DataFrame({"review_id": [f"A{i + 1:03d}" for i in range(60)], "question_id": q,
                      "gold_diagnosis": [f"gold {i}" for i in range(60)], "gold_mesh": "Neoplasms",
                      "answer": [f"{label} answer {i}" for i in range(60)], "answer_mesh": "(not linked)",
                      "human": "", "notes": ""})
    k = pd.DataFrame({"review_id": s["review_id"], "condition": ["none", "fused_revise", "bm25"] * 20, "auto": lv,
                      "rule": "same_mesh"})
    path = tmp / label / "review_answers_test.csv"
    path.parent.mkdir()
    s.to_csv(path, index=False, encoding="utf-8-sig")
    k.to_csv(ars.key_path(path), index=False, encoding="utf-8-sig")
    return path


def test_build_and_collect(tmp_path):
    src = {"14b": fake_sheet(tmp_path, "14b", 0), "72b": fake_sheet(tmp_path, "72b", 5)}
    sheet, key = ars.draw({k: ars.pool_from_sheet(v) for k, v in src.items()}, 10, 0, "T")
    assert len(sheet) == 60 and sheet["question_id"].is_unique
    assert list(sheet.columns) == ars.COLUMNS and (sheet["human"] == "").all()
    assert key.groupby(["model", "auto"]).size().eq(10).all()
    assert list(key["review_id"]) == list(sheet["review_id"]) and sheet["review_id"].iloc[0].startswith("T")
    m = sheet.merge(key, on="review_id")
    assert m.apply(lambda r: r["answer"].startswith(r["model"]), axis=1).all()

    out = tmp_path / "review.xlsx"
    ars.write_xlsx(sheet, out)
    with pytest.raises(SystemExit):
        ars.collect(out)                               # nothing filled yet

    from openpyxl import load_workbook
    wb = load_workbook(out)
    ws = wb["Review"]
    assert [c.value for c in ws[1]] == ars.COLUMNS and ws.max_row == 61
    assert str(ws.data_validations.dataValidation[0].sqref) == "G2:G61"
    for i in range(2, 62):
        ws.cell(i, 7).value = ["Same ", "related", "other"][i % 3]
    wb.save(out)
    back = ars.collect(out)
    assert len(back) == 60 and set(back["human"]) == {"same", "related", "other"}
    assert list(back["review_id"]) == list(sheet["review_id"])


def test_build_from_answers_matches_the_judge_cache(tmp_path):
    """Pairs drawn from the answers files are spelled as 12_judge.py spells them, so its cached grades apply."""
    import json
    from pathographrag.judge import judge_prompt

    bench = tmp_path / "bench"
    bench.mkdir()
    recs = [{"case_id": f"Q{i}", "gold": {"final_diagnosis": f"gold {i}",
                                          "concepts": [{"mesh_name": "Lymphoma"}, {"mesh_name": None}] if i % 2 else []}}
            for i in range(40)]
    (bench / "benchmark_test.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    gold = ars.gold_mesh_of(bench)
    pools = {}
    for j, label in enumerate(("14b", "72b")):
        rows = [{"case_id": f"Q{i}", "condition": c, "diagnosis": ("" if i == 3 else f"=dx {label} {i} {c}"),
                 "diagnosis_mesh": ("Neoplasms" if i % 3 else ""), "level": (i + k) % 3, "rule": "same_mesh"}
                for i in range(40) for k, c in enumerate(("none", "fused", "fused_revise"))]
        path = tmp_path / f"answers_{label}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        pools[label] = ars.pool_from_answers(path, gold, j)
    sheet, key = ars.draw(pools, 5, 0, "T")
    assert len(sheet) == 30 and sheet["question_id"].is_unique and "Q3" not in set(sheet["question_id"])
    assert key.groupby(["model", "auto"]).size().eq(5).all()
    gold_mesh = {r["case_id"]: "; ".join(x.get("mesh_name") or "(not linked)" for x in r["gold"].get("concepts") or [])
                 for r in recs}
    m = sheet.merge(key, on="review_id")
    for r in m.itertuples(index=False):
        a = pd.read_parquet(tmp_path / f"answers_{r.model}.parquet")
        src = a[(a["case_id"] == r.question_id) & (a["condition"] == r.condition)].iloc[0]
        assert AUTO_OK(src["level"], r.auto)
        # as 12_judge builds the prompt for the answers file, and for the sheet
        from_answers = judge_prompt(f"gold {r.question_id[1:]}", gold_mesh[r.question_id], src["diagnosis"],
                                    src["diagnosis_mesh"])
        from_sheet = judge_prompt(r.gold_diagnosis, r.gold_mesh, r.answer, r.answer_mesh)
        assert from_answers == from_sheet
    out = tmp_path / "review.xlsx"
    ars.write_xlsx(sheet, out)
    from openpyxl import load_workbook
    ws = load_workbook(out)["Review"]
    assert ws.cell(2, 5).data_type == "s" and ws.cell(2, 5).value.startswith("=dx")


def AUTO_OK(level, auto):
    return {2: "same", 1: "related", 0: "other"}[int(level)] == auto
