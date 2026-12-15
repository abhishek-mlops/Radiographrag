#!/usr/bin/env python3
"""Step 9: build the masked-diagnosis benchmark from the dev and test splits.

    python3.10 scripts/09_build_benchmark.py --selection-dir data/interim/01_pathology \
        --text-dir data/interim/04_text --split-dir data/interim/02_split \
        --extract-dir data/interim/05_extract --encode-dir data/interim/06_encode \
        --alt-encode quiltnet=data/interim/06_encode_quiltnet --multicare-dir data/raw/multicare \
        --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
        --mesh-cache data/interim/07_graph/mesh_cache --out-dir data/interim/09_benchmark

Needs the vLLM server for the leak check (--no-leak-check skips it). Writes benchmark_test.jsonl and
benchmark_dev.jsonl (one masked question per line, with its gold answer), exclusions.csv (dropped cases
and why), duplicate_images.csv, leak_terms.csv (words the leak check masked), leak_rejected.csv (leak claims
that did not hold up), review_test.csv (50 test questions to check by hand) and benchmark_report.md. See
pathographrag/benchmark.py for the masking rules.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.benchmark import (  # noqa: E402
    GOLD_SCHEMA, GOLD_SYSTEM, JUDGE_SCHEMA, JUDGE_SYSTEM, LEAK_SCHEMA, LEAK_SYSTEM, MASK, NAMES_IT, check_gold,
    gold_prompt, judge_prompt, leak_prompt, marker_named, mask_forms, mask_sentence, mask_term,
    nonspecific, parse_leaks, unsupported_expansion,
    pixel_duplicates, profile_for,
)
from pathographrag.diagnosis import abbreviations, veterinary  # noqa: E402
from pathographrag.graph import consolidate_markers  # noqa: E402
from pathographrag.mesh import MeshVocab, link_diagnosis, make_linkers  # noqa: E402

def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def as_list(x):
    return [v for v in x] if isinstance(x, (list, np.ndarray)) else []


def clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [clean(x) for x in v]
    if v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("selection", "text", "split", "extract", "encode"):
        p.add_argument(f"--{a}-dir", required=True, type=Path)
    p.add_argument("--alt-encode", action="append", default=[], help="model=dir, e.g. quiltnet=data/interim/06_encode_quiltnet")
    p.add_argument("--image-model", default="conch")
    p.add_argument("--multicare-dir", required=True, type=Path, help="For the pixel-duplicate check")
    p.add_argument("--mesh-desc", type=Path, default=None)
    p.add_argument("--mesh-supp", type=Path, default=None)
    p.add_argument("--mesh-cache", type=Path, default=None, help="Reuse step 7's parsed MeSH (its mesh_cache folder)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--splits", default="test,dev")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--no-leak-check", action="store_true",
                   help="Skip the LLM gold and leak checks (not for the final benchmark)")
    p.add_argument("--leak-rounds", type=int, default=3, help="Leak-check rounds before a case is dropped")
    p.add_argument("--review-n", type=int, default=50)
    p.add_argument("--review-exclude", action="append", default=[], type=Path,
                   help="A filled review sheet: its cases are not drawn again (repeatable)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    t0 = time.time()
    out = args.out_dir
    (out / "cache").mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",")]

    # -- inputs ------------------------------------------------------------------------------------------
    case_split = pd.read_parquet(args.split_dir / "case_split.parquet").set_index("case_id")["split"]
    image_split = pd.read_parquet(args.split_dir / "image_split.parquet").set_index("file")["split"]
    cases = pd.read_parquet(args.selection_dir / "pathology_cases.parquet").set_index("case_id")
    arts = pd.read_parquet(args.selection_dir / "pathology_articles.parquet")
    kw_cols = [c for c in ("keywords", "mesh_terms", "major_mesh_terms") if c in arts.columns]
    art_info = {str(r["pmcid"]): (str(r.get("title") or ""), "; ".join(dict.fromkeys(
        str(x) for c in kw_cols for x in as_list(r.get(c))))) for r in arts.to_dict("records")}

    def about(cid):              # the article's title and keywords: they name the diagnosis, the query never shows them
        pm = str(cases.at[cid, "pmcid"]) if cid in cases.index else ""
        return art_info.get(pm, ("", ""))
    images = pd.read_parquet(args.selection_dir / "pathology_images.parquet")
    images["split"] = images["file"].map(image_split)
    ext = pd.read_parquet(args.extract_dir / "case_extraction.parquet").set_index("case_id")
    ext["split"] = ext.index.map(case_split)              # the frozen split decides, not a copy made in step 5
    sentences = pd.read_parquet(args.text_dir / "sentences.parquet", columns=["case_id", "sent_id", "text"])
    sent_by_case = {c: list(zip(g["sent_id"], g["text"])) for c, g in sentences.groupby("case_id", sort=False)}
    cm = pd.read_parquet(args.extract_dir / "case_markers.parquet")
    im = pd.read_parquet(args.extract_dir / "image_markers.parquet")
    cm_by_case = dict(tuple(cm.groupby("case_id", sort=False)))
    im_by_file = dict(tuple(im.groupby("file", sort=False)))

    # embeddings rows for duplicates and for the retrievers later
    enc_dirs = {args.image_model: args.encode_dir} | dict(a.split("=", 1) for a in args.alt_encode)
    emb_arrays, row_maps = [], {}
    for i, (m, d) in enumerate(enc_dirs.items()):
        t = pd.read_parquet(Path(d) / f"images_{m}.parquet", columns=["file", "ok"])
        rows = {f: k for k, (f, ok) in enumerate(zip(t["file"], t["ok"])) if ok}
        row_maps[m] = rows
        images[f"emb_row_{i}"] = images["file"].map(lambda f, r=rows: r.get(f, -1)).astype(int)
        emb_arrays.append(np.load(Path(d) / f"images_{m}.npy"))

    eligible = ext[ext["split"].isin(splits) & ext["benchmark_eligible"].fillna(False).astype(bool)].copy()
    excluded = []
    print("Eligible cases: " + ", ".join(f"{s} {int((eligible['split'] == s).sum()):,}" for s in splits))

    # -- duplicates of graph images -------------------------------------------------------------------------
    held = images[images["split"].isin(splits)]
    graph_imgs = images[images["split"] == "graph"]
    print("Checking dev/test images for pixel duplicates among graph images ...")
    dups = pixel_duplicates(held, graph_imgs, emb_arrays, args.multicare_dir)
    dups.to_csv(out / "duplicate_images.csv", index=False)
    for cid, g in dups.groupby("case_id"):
        if cid in eligible.index:
            excluded.append({"case_id": cid, "split": eligible.at[cid, "split"], "reason": "duplicate_image_in_graph",
                             "detail": f"{g['file'].iat[0]} = {g['graph_file'].iat[0]} (Hamming {g['hamming'].iat[0]})"})
    eligible = eligible.drop(index=[e["case_id"] for e in excluded if e["case_id"] in eligible.index])

    # -- veterinary cases that step 5 missed ("three one-month-old donkey foals") -----------------------------------
    for cid in list(eligible.index):
        sents = sent_by_case.get(cid, [])
        if veterinary(" ".join(t for _, t in sents), " ".join(t for _, t in sents[:3])):
            excluded.append({"case_id": cid, "split": eligible.at[cid, "split"], "reason": "veterinary",
                             "detail": " ".join(t for _, t in sents[:1])[:200]})
            eligible = eligible.drop(index=cid)

    from pathographrag.llm import LLMClient, run_batch
    client = None if args.no_leak_check else LLMClient(args.base_url, args.model)

    # -- gold check: the recorded diagnosis against the text (biopsy vs resection, abbreviations) --------------------
    gold = {cid: ("skipped", row["final_diagnosis"]) for cid, row in eligible.iterrows()}
    checked_text = {}
    if client is not None and len(eligible):
        items = []
        for cid, row in eligible.iterrows():
            gp = gold_prompt(row["final_diagnosis"], [(int(s), t) for s, t in sent_by_case.get(cid, [])], *about(cid))
            items.append((f"{cid}:{hashlib.sha1(gp.encode()).hexdigest()[:12]}", gp))
        res = run_batch(client, items, GOLD_SYSTEM, GOLD_SCHEMA, out / "cache" / "gold_check.jsonl", max_tokens=200,
                        concurrency=args.concurrency, label="gold check")
        for (key, _), (cid, row) in zip(items, eligible.iterrows()):
            rec = res.get(key) or {}
            sents = {int(s): t for s, t in sent_by_case.get(cid, [])}
            gold[cid] = ("error", row["final_diagnosis"]) if rec.get("error") or not rec.get("output") else \
                check_gold(rec["output"], row["final_diagnosis"], sents, " ".join(sents.values()), " ".join(about(cid)))
            checked_text[cid] = (rec.get("output") or {}).get("final_diagnosis")

    # a diagnosis naming no disease is not a fair question
    for cid in list(eligible.index):
        if nonspecific(gold[cid][1]):
            excluded.append({"case_id": cid, "split": eligible.at[cid, "split"], "reason": "nonspecific_diagnosis",
                             "detail": str(gold[cid][1])[:200]})
            eligible = eligible.drop(index=cid)

    # -- masking -------------------------------------------------------------------------------------------------
    held = images[images["split"].isin(splits)].sort_values("file")
    held_by_case = dict(tuple(held.groupby("case_id", sort=False)))
    vocab = MeshVocab.from_files(args.mesh_desc, args.mesh_supp, cache_dir=args.mesh_cache or out / "mesh_cache") \
        if args.mesh_desc else None
    dx_linker = make_linkers(vocab)[0] if vocab is not None else None
    recs = {}
    for cid, row in eligible.iterrows():
        sents = [(int(s), t) for s, t in sent_by_case.get(cid, [])]
        full = " ".join(t for _, t in sents)
        status, dx = gold[cid]
        imgs = held_by_case.get(cid, held.iloc[:0])
        # abbreviations are learnt from the text, the captions and the title ("pulmonary epithelioid angiosarcoma
        # (PEA)" may be defined only in a caption)
        prof = profile_for(dx, row["primary_site"], " ".join([full, *imgs["caption"].fillna(""), *about(cid)]))
        step5 = {int(x) for x in as_list(row["mask_sentences"])}
        # sentences naming the diagnosis: its words are masked in place, the rest stays as evidence ("CD117 and DOG1
        # positive, consistent with [diagnosis withheld]"); a sentence still naming it after that is hidden
        visible, masked_ids, hidden = {}, [], []
        for sid, t in sents:
            m, what = mask_sentence(t, prof, flagged=sid in step5)
            if what == "hidden":
                hidden.append(sid)
                continue
            if what == "masked":
                masked_ids.append(sid)
            visible[sid] = m
        if not any(MASK not in t or len(t.replace(MASK, "").split()) > 3 for t in visible.values()):
            excluded.append({"case_id": cid, "split": row["split"], "reason": "no_text_left", "detail": ""})
            continue
        cap_texts, cap_of_file, n_spans = [], {}, 0
        for f, c in zip(imgs["file"], imgs["caption"].fillna("")):
            masked, what = mask_sentence(c, prof)       # also word by word ("lung lesion ... was adenocarcinoma")
            if what == "hidden":
                masked = "[caption withheld]"
            n_spans += masked.count(MASK)
            if masked not in cap_texts:
                cap_texts.append(masked)
            cap_of_file[f] = cap_texts.index(masked)
        recs[cid] = {"row": row, "dx": dx, "gold_check": status, "profile": prof, "full": full, "step5": sorted(step5),
                     "hidden": hidden, "masked_ids": masked_ids, "sents": visible, "caps": cap_texts,
                     "cap_of_file": cap_of_file, "imgs": imgs, "spans": n_spans, "terms": [], "rejected": [],
                     "rounds": 0, "leak_check": "skipped"}

    # -- LLM leak check: up to three rounds, masking the words it names ---------------------------------------------
    def prompt(r):
        caps = [(i + 1, t) for i, t in enumerate(r["caps"]) if t.strip()]
        return leak_prompt(r["dx"], r["profile"]["aliases"], list(r["sents"].items()), caps)

    if client is not None and recs:
        todo = list(recs)
        for rnd in range(1, args.leak_rounds + 1):
            # keyed by case and prompt: when the masking changes (a new step 5 run), the check runs again
            prompts = {cid: prompt(recs[cid]) for cid in todo}
            keys = {cid: f"{cid}:{hashlib.sha1(prompts[cid].encode()).hexdigest()[:12]}" for cid in todo}
            res = run_batch(client, [(keys[c], prompts[c]) for c in todo], LEAK_SYSTEM, LEAK_SCHEMA,
                            out / "cache" / f"leak_v2_round{rnd}.jsonl", max_tokens=500, concurrency=args.concurrency,
                            label=f"leak check round {rnd}")
            found = {}
            for cid in todo:
                r, rec = recs[cid], res.get(keys[cid]) or {}
                if rec.get("error") or not rec.get("output"):
                    r["leak_check"] = "error"
                    continue
                r["rounds"] = rnd
                caps = {i + 1: t for i, t in enumerate(r["caps"])}
                ok, ask, bad = parse_leaks(rec["output"], r["sents"], caps, r["profile"], r["dx"])
                r["rejected"] += [{"round": rnd, "item": i, "words": w, "reason": why} for i, w, why in bad]
                found[cid] = ([(i, w, "alias") for i, w in ok], ask)
            # the second opinion, without the case: does each phrase name the diagnosis?
            jkey = {(recs[c]["dx"], w.lower()): hashlib.sha1(f"{recs[c]['dx']}|{w.lower()}".encode()).hexdigest()[:16]
                    for c, (_, ask) in found.items() for _, w in ask}
            jprompt = {k: judge_prompt(dx, w) for (dx, w), k in jkey.items()}
            verdict = {}
            if jprompt:
                jres = run_batch(client, list(jprompt.items()), JUDGE_SYSTEM, JUDGE_SCHEMA, out / "cache" / "leak_judge.jsonl",
                                 max_tokens=30, concurrency=args.concurrency, label=f"judging claims, round {rnd}")
                verdict = {k: (v.get("output") or {}).get("relation", "judge_failed") if not v.get("error")
                           else "judge_failed" for k, v in jres.items()}
            nxt = []
            for cid, (ok, ask) in found.items():
                r = recs[cid]
                for item, words in ask:
                    rel = verdict.get(jkey[(r["dx"], words.lower())], "judge_failed")
                    if rel in NAMES_IT or rel == "judge_failed":      # a failed judgement errs on masking
                        ok.append((item, words, rel))
                    else:
                        r["rejected"].append({"round": rnd, "item": item, "words": words, "reason": f"judged_{rel}"})
                if not ok:
                    r["leak_check"] = "clean" if rnd == 1 else "repaired"
                    continue
                if rnd == args.leak_rounds:
                    r["leak_check"] = "leaks"
                    r["terms"] += [{"round": rnd, "item": i, "words": w, "how": how, "masked": 0} for i, w, how in ok]
                    continue
                seen = set()
                for item, words, how in ok:             # every occurrence, in every sentence and caption
                    if words.lower() in seen:
                        continue
                    seen.add(words.lower())
                    n = 0
                    for form in mask_forms(words):      # an organism also as genus and abbreviated name
                        for sid, t in list(r["sents"].items()):
                            new_t, k = mask_term(t, form)
                            if k and sid not in r["masked_ids"]:
                                r["masked_ids"].append(sid)
                            r["sents"][sid], n = new_t, n + k
                        for i, t in enumerate(r["caps"]):
                            r["caps"][i], k = mask_term(t, form)
                            n += k
                    r["terms"].append({"round": rnd, "item": item, "words": words, "how": how, "masked": n})
                nxt.append(cid)
            todo = nxt
            if not todo:
                break
        for cid in list(recs):
            r = recs[cid]
            if r["leak_check"] in ("leaks", "error"):
                last = [t["words"] for t in r["terms"] if t["round"] == r["rounds"]]
                excluded.append({"case_id": cid, "split": r["row"]["split"],
                                 "reason": "leak_not_repaired" if r["leak_check"] == "leaks" else "leak_check_failed",
                                 "detail": "; ".join(last)[:200]})
                del recs[cid]

    # -- records ---------------------------------------------------------------------------------------------------
    files = {s: open(out / f"benchmark_{s}.jsonl", "w", encoding="utf-8") for s in splits}
    stats = []
    for cid, r in recs.items():
        row = r["row"]
        local = {sf: lf for sf, lf in abbreviations(r["full"])}
        links = link_diagnosis(dx_linker, r["dx"], local) if dx_linker else [(r["dx"], None)]
        concepts = [{"text": t, "mesh_ui": h["ui"] if h else None, "mesh_name": h["name"] if h else None,
                     "method": h["method"] if h else "text", "score": h["score"] if h else None} for t, h in links]
        uis = [c["mesh_ui"] for c in concepts if c["mesh_ui"]]
        ancestors = sorted({p_ for _, p_ in vocab.is_a_closure(uis)}) if vocab is not None and uis else []
        img_rows = [{"file": ir["file"], "relpath": ir["relpath"], "stain_primary": ir["stain_primary"],
                     "stains": [str(x) for x in as_list(ir["stains"])], "image_kind": ir["image_kind"],
                     "caption": r["caps"][r["cap_of_file"][ir["file"]]],
                     **{f"emb_row_{m}": int(row_maps[m].get(ir["file"], -1)) for m in row_maps}}
                    for _, ir in r["imgs"].iterrows()]
        vis_ids = set(r["sents"])
        c_m = cm_by_case.get(cid, cm.iloc[:0])
        i_m = [im_by_file[f] for f in r["imgs"]["file"] if f in im_by_file]
        gm = pd.concat([c_m.assign(source="case_text")] + [x.assign(source="caption") for x in i_m], ignore_index=True)
        gold_markers = consolidate_markers(gm.assign(case_id=cid))
        vis_cm = c_m[c_m["sent_id"].isin(vis_ids)]
        vis_im = pd.concat(i_m or [im.iloc[:0]], ignore_index=True)
        visible_markers = [{"marker": m, "result": res, "source": src} for m, res, src in
                           list(zip(vis_cm["marker"], vis_cm["result"], ["case_text"] * len(vis_cm)))
                           + list(zip(vis_im["marker"], vis_im["result"], ["caption"] * len(vis_im)))]
        c = cases.loc[cid] if cid in cases.index else {}
        record = {
            "case_id": cid, "pmcid": clean(c.get("pmcid")), "split": row["split"],
            "age": clean(c.get("age")), "gender": clean(c.get("gender")),
            "query": {"sentences": [{"sent_id": s, "text": t} for s, t in r["sents"].items()],
                      "text": " ".join(r["sents"].values()), "images": img_rows, "visible_markers": visible_markers},
            "gold": {"final_diagnosis": r["dx"], "extracted_diagnosis": row["final_diagnosis"],
                     "gold_check": r["gold_check"], "gold_check_text": checked_text.get(cid),
                     "expansion_suspect": unsupported_expansion(r["dx"]),
                     "marker_named": marker_named(r["dx"]),
                     "concepts": concepts, "mesh_uis": uis, "ancestor_uis": ancestors,
                     "differentials": [str(x) for x in as_list(row["differential_diagnoses"])],
                     "primary_site": clean(row["primary_site"]), "diagnosis_basis": clean(row["diagnosis_basis"]),
                     "pathology_based": bool(row["pathology_based"]),
                     "markers": [{k: clean(v) for k, v in m.items() if k != "case_id"}
                                 for m in gold_markers.to_dict("records")]},
            "masking": {"step5_sentences": r["step5"], "hidden_sentences": sorted(r["hidden"]),
                        "masked_sentences": sorted(r["masked_ids"]),
                        "caption_spans_masked": r["spans"], "leak_check": r["leak_check"], "leak_rounds": r["rounds"],
                        "leak_terms": r["terms"], "leak_rejected": r["rejected"]},
        }
        files[row["split"]].write(json.dumps(record, ensure_ascii=False) + "\n")
        stats.append({"case_id": cid, "split": row["split"], "n_hidden": len(r["hidden"]),
                      "n_masked_s": len(r["masked_ids"]), "gold_check": r["gold_check"],
                      "extracted": row["final_diagnosis"], "marker_named": marker_named(r["dx"]),
                      "spans": r["spans"], "leak_check": r["leak_check"], "n_terms": len(r["terms"]),
                      "n_masked": sum(t["masked"] for t in r["terms"]), "n_rejected": len(r["rejected"]),
                      "linked": bool(uis), "method": concepts[0]["method"] if concepts else "text",
                      "mesh_name": concepts[0]["mesh_name"] if concepts else None,
                      "pathology_based": bool(row["pathology_based"]), "n_images": len(img_rows), "dx": r["dx"]})
    for f in files.values():
        f.close()
    st = pd.DataFrame(stats)
    ex = pd.DataFrame(excluded, columns=["case_id", "split", "reason", "detail"])
    ex.to_csv(out / "exclusions.csv", index=False)
    terms = pd.DataFrame([{"case_id": cid, "split": r["row"]["split"], "dx": r["dx"], **t}
                          for cid, r in recs.items() for t in r["terms"]],
                         columns=["case_id", "split", "dx", "round", "item", "words", "how", "masked"])
    rejected = pd.DataFrame([{"case_id": cid, "split": r["row"]["split"], "dx": r["dx"], **t}
                             for cid, r in recs.items() for t in r["rejected"]],
                            columns=["case_id", "split", "dx", "round", "item", "words", "reason"])
    terms.to_csv(out / "leak_terms.csv", index=False)
    rejected.to_csv(out / "leak_rejected.csv", index=False)

    # -- review sheet ------------------------------------------------------------------------------------------------
    if "test" in splits and len(st):
        recs_test = [json.loads(x) for x in (out / "benchmark_test.jsonl").read_text(encoding="utf-8").splitlines()]
        done = set()
        for f in args.review_exclude:                  # questions already reviewed: draw new ones
            done |= set(pd.read_csv(f)["case_id"])
        recs_test = [r for r in recs_test if r["case_id"] not in done]
        random.Random(args.seed).shuffle(recs_test)

        def changed(r):                      # the original wording of every sentence hidden or changed
            hid, mod = set(r["masking"]["hidden_sentences"]), set(r["masking"]["masked_sentences"])
            return " ".join(f"[{s}{' hidden' if int(s) in hid else ''}] {t}" for s, t in sent_by_case.get(r["case_id"], [])
                            if int(s) in hid | mod)

        sheet = pd.DataFrame([{
            "review_id": f"R{i + 1:03d}", "case_id": r["case_id"], "gold_diagnosis": r["gold"]["final_diagnosis"],
            "gold_check": r["gold"]["gold_check"], "extracted_diagnosis": r["gold"]["extracted_diagnosis"],
            "gold_mesh": "; ".join(c["mesh_name"] or "(not linked)" for c in r["gold"]["concepts"]),
            "masked_text": r["query"]["text"][:32000],
            "masked_captions": " | ".join(dict.fromkeys(x["caption"] for x in r["query"]["images"]))[:32000],
            "changed_sentences": changed(r)[:32000],
            "masked_words": "; ".join(dict.fromkeys(t["words"] for t in r["masking"]["leak_terms"])),
            "gold_mesh_ok": "", "still_reveals": "", "hid_evidence": "", "notes": ""}
            for i, r in enumerate(recs_test[:args.review_n])],
            columns=["review_id", "case_id", "gold_diagnosis", "gold_check", "extracted_diagnosis", "gold_mesh",
                     "masked_text", "masked_captions", "changed_sentences", "masked_words", "gold_mesh_ok",
                     "still_reveals", "hid_evidence", "notes"])
        sheet.to_csv(out / "review_test.csv", index=False, encoding="utf-8-sig")

    # -- report ---------------------------------------------------------------------------------------------------------
    rep = ["# Step 9 data card: masked-diagnosis benchmark", "",
           f"Splits: {', '.join(splits)}. Leak check: " + ("skipped" if args.no_leak_check else f"{args.model}") + ".", "",
           "| Split | Eligible | Excluded | Benchmark | of which pathology-based |", "| --- | ---: | ---: | ---: | ---: |"]
    for s in splits:
        n_el = int((ext["split"] == s).mul(ext["benchmark_eligible"].fillna(False).astype(bool)).sum())
        n_ex = int((ex["split"] == s).sum())
        n_b = int((st["split"] == s).sum()) if len(st) else 0
        n_p = int(st.loc[st["split"] == s, "pathology_based"].sum()) if len(st) else 0
        rep.append(f"| {s} | {n_el:,} | {n_ex:,} | **{n_b:,}** | {n_p:,} |")
    rep += ["", "Excluded, by reason: " + (", ".join(f"{k} {v:,}" for k, v in ex["reason"].value_counts().items())
                                         or "none"), ""]
    if len(dups):
        rep += ["Dev/test images that are pixel duplicates of graph images:", "",
                "| Image | Graph image | Cosine | Hamming |", "| --- | --- | ---: | ---: |"]
        rep += [f"| {a} | {b} | {c} | {h} |" for a, b, c, h in dups[["file", "graph_file", "cosine", "hamming"]].values]
        rep.append("")
    if len(st):
        gc = st["gold_check"].value_counts()
        rep += ["## Gold check", "",
                "The recorded final diagnosis is checked against the text, the article title and its keywords (the "
                "conclusion after the whole workup, not a mimic; abbreviations written out only as these define them). "
                "A correction is used only if its words are in the sentence cited, its neighbours or the title and "
                "keywords; otherwise the recorded diagnosis is kept (unverified). Added detail alone is not a "
                "correction.", "",
                "- " + ", ".join(f"{k} {v:,}" for k, v in gc.items()), ""]
        ch = st[st["gold_check"].isin(["corrected", "expanded"]) & (st["split"] == "dev")].head(20)
        if len(ch):
            rep += ["Changed gold diagnoses (dev cases):", "", "| Recorded | Now | Why |", "| --- | --- | --- |"]
            rep += [f"| {str(a)[:70]} | {str(b)[:70]} | {c} |" for a, b, c in zip(ch["extracted"], ch["dx"], ch["gold_check"])]
            rep.append("")
        un = st[(st["split"] == "dev") & (st["gold_check"] == "unverified")].head(8)
        if len(un):
            rep += ["Corrections not used (dev cases; the recorded diagnosis is kept): " +
                    "; ".join(str(x)[:60] for x in un["extracted"]), ""]
        rep += ["## Masking", "",
                "Sentences that name the diagnosis keep their other words: only the name is replaced by "
                f"{MASK}; a sentence still naming it after that is hidden.", "",
                f"- Sentences with words masked in place: {int(st['n_masked_s'].sum()):,} in "
                f"{int((st['n_masked_s'] > 0).sum()):,} cases; hidden entirely: {int(st['n_hidden'].sum()):,} in "
                f"{int((st['n_hidden'] > 0).sum()):,} cases",
                f"- Caption spans naming the diagnosis replaced: {int(st['spans'].sum()):,} in "
                f"{int((st['spans'] > 0).sum()):,} cases",
                f"- Diagnosis named after a marker (IgG4-related disease, HER2-positive ...; flagged as marker_named, "
                f"its key evidence cannot be shown): {int(st['marker_named'].sum()):,}", ""]
        if not args.no_leak_check:
            judged = rejected["reason"].str.startswith("judged_") if len(rejected) else pd.Series(dtype=bool)
            how = terms["how"].value_counts() if len(terms) else pd.Series(dtype=int)
            rep += ["## Leak check", "",
                    "The model, told the diagnosis, names the words that still give it away. A claim is screened (the "
                    "words must be in the case and be more than marker results or generic words), then judged on its "
                    "own, without the case: does this phrase name the diagnosis? Words that do are masked everywhere "
                    "in the case, and the case is "
                    f"checked again (at most {args.leak_rounds} rounds).", "",
                    "- Kept cases: " + ", ".join(f"{k} {v:,}" for k, v in st["leak_check"].value_counts().items())
                    + " (repaired = words were masked and the next check found none)",
                    f"- Words masked: {len(terms):,} terms, {int(terms['masked'].sum()) if len(terms) else 0:,} "
                    f"occurrences, in {terms['case_id'].nunique() if len(terms) else 0:,} cases; by how they were "
                    "accepted: " + (", ".join(f"{k} {v:,}" for k, v in how.items()) or "none"),
                    f"- Claims rejected by the screen: {int((~judged).sum()):,} ("
                    + (", ".join(f"{k} {v:,}" for k, v in rejected.loc[~judged, "reason"].value_counts().items())
                       or "none") + ")",
                    f"- Claims rejected by the judge: {int(judged.sum()):,} ("
                    + (", ".join(f"{k[7:]} {v:,}" for k, v in rejected.loc[judged, "reason"].value_counts().items())
                       or "none") + ")", ""]
            dt = terms[terms["split"] == "dev"].drop_duplicates("case_id").head(15)
            if len(dt):
                rep += ["Words masked (dev cases):", "", "| Diagnosis | Masked words | Judged as | Round |",
                        "| --- | --- | --- | ---: |"]
                rep += [f"| {str(d)[:60]} | {str(w)[:80].replace('|', '/')} | {h} | {n} |"
                        for d, w, h, n in zip(dt["dx"], dt["words"], dt["how"], dt["round"])]
                rep.append("")
            dj = rejected[(rejected["split"] == "dev") & judged].drop_duplicates("case_id").head(15) if len(rejected) \
                else rejected
            if len(dj):
                rep += ["Claims the judge rejected (dev cases):", "", "| Diagnosis | Claimed words | Judged as |",
                        "| --- | --- | --- |"]
                rep += [f"| {str(d)[:60]} | {str(w)[:80].replace('|', '/')} | {why[7:]} |"
                        for d, w, why in zip(dj["dx"], dj["words"], dj["reason"])]
                rep.append("")
            dl = ex[(ex["split"] == "dev") & (ex["reason"] == "leak_not_repaired")].head(10)
            if len(dl):
                rep += [f"Still leaking after {args.leak_rounds} rounds, dropped (dev cases):", "",
                        "| Diagnosis | Words named in the last round |", "| --- | --- |"]
                rep += [f"| {str(ext.at[c, 'final_diagnosis'])[:60]} | {str(w)[:100].replace('|', '/')} |"
                        for c, w in zip(dl["case_id"], dl["detail"])]
                rep.append("")
            dr = rejected[(rejected["split"] == "dev") & ~judged & ~rejected["reason"].isin(["empty"])] \
                .drop_duplicates("case_id").head(10) if len(rejected) else rejected
            if len(dr):
                rep += ["Claims rejected by the screen (dev cases, without the empty ones):", "",
                        "| Diagnosis | Claimed words | Why rejected |", "| --- | --- | --- |"]
                rep += [f"| {str(d)[:60]} | {str(w)[:80].replace('|', '/')} | {why} |"
                        for d, w, why in zip(dr["dx"], dr["words"], dr["reason"])]
                rep.append("")
        t = st[st["split"] == "test"]
        if len(t):
            rep += ["## Gold diagnoses (test)", "",
                    f"- Linked to MeSH: {pct(int(t['linked'].sum()), len(t))} (by method: "
                    + ", ".join(f"{k} {v:,}" for k, v in t["method"].value_counts().items()) + ")",
                    f"- MeSH concept as specific as the diagnosis (exact, unordered or fuzzy link): "
                    f"{pct(int(t['method'].isin(['exact', 'unordered', 'fuzzy']).sum()), len(t))}; a broader concept "
                    f"(general link: 'Carcinoma' for urothelial carcinoma): {pct(int((t['method'] == 'general').sum()), len(t))}. "
                    "Scoring by MeSH code alone is only fair for the first group; the others need the text judged.",
                    f"- Distinct gold concepts: {t['mesh_name'].nunique():,}; images per question: median "
                    f"{t['n_images'].median():.0f}", "", "Most frequent gold diagnoses (test):", ""]
            rep += [f"- {k}: {v}" for k, v in t["mesh_name"].fillna("(not linked)").value_counts().head(15).items()]
            rep.append("")
    rep += [f"Review sheet: review_test.csv ({min(args.review_n, int((st['split'] == 'test').sum()) if len(st) else 0)} "
            "test questions): fill gold_mesh_ok, still_reveals and hid_evidence (yes/no); changed_sentences shows "
            "the original wording of every sentence changed or hidden.", ""]
    (out / "benchmark_report.md").write_text("\n".join(rep), encoding="utf-8")
    (out / "benchmark_meta.json").write_text(json.dumps({
        "splits": splits, "leak_check": not args.no_leak_check, "model": args.model, "image_model": args.image_model,
        "alt": dict(a.split("=", 1) for a in args.alt_encode), "encode_dir": str(args.encode_dir),
        "leak_rounds": args.leak_rounds, "seconds": round(time.time() - t0), "mask_token": MASK}, indent=2))
    print("\n".join(rep))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
