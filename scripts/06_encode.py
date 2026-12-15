    #!/usr/bin/env python3
"""Step 6 (GPU): embed pathology or radiology images, captions and case-text chunks.

    python3.10 scripts/06_encode.py --selection-dir data/interim/01_pathology \
        --text-dir data/interim/04_text --split-dir data/interim/02_split \
        --multicare-dir data/raw/multicare --out-dir data/interim/06_encode --device cuda:0

    python3.10 scripts/06_encode.py --domain radiology --selection-dir data/interim/01_radiology \
        --text-dir data/interim/04_radiology_text --split-dir data/interim/02_radiology_split \
        --multicare-dir data/raw/multicare --out-dir data/interim/06_radiology_encode --device cuda:0

What is encoded:
- every pathology image, in all splits (images do not reveal the diagnosis in words, and test images
  are needed as queries later), with the image-text model (--image-model, default quiltnet);
- the captions of graph-split images, with the same model's text encoder (one shared space);
- the case-text chunks of graph-split cases with MedCPT, each as [article title, chunk text].
Dev and test captions and text are not encoded here: they become queries only after the diagnosis is
masked, and are encoded then.

Writes images_<model>.npy/.parquet, captions_<model>.npy/.parquet, chunks_<text-model>.npy/.parquet,
encode_meta.json and encode_report.md (counts, unreadable images, and sanity checks: image-to-caption
retrieval, stain agreement of image neighbours, near-duplicates of dev/test images among graph images).
Vectors are L2-normalised float16; row i of each .npy is row i of its .parquet.

CONCH (--image-model conch) needs approved access to MahmoodLab/CONCH on Hugging Face, a token
(HF_TOKEN or `huggingface-cli login`) and `pip install git+https://github.com/Mahmoodlab/CONCH.git`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathographrag.encoders import (  # noqa: E402
    IMAGE_MODELS, TEXT_MODELS, ChunkEncoder, ImageTextEncoder, cross_modal_recall, near_duplicates,
    neighbour_agreement,
)
from pathographrag.extract import caption_key  # noqa: E402

UNSPECIFIC_STAINS = {"unknown", "multiple", "none", None}


def save(out: Path, name: str, emb: np.ndarray, table: pd.DataFrame) -> None:
    assert len(emb) == len(table), (name, len(emb), len(table))
    np.save(out / f"{name}.npy", emb)
    table.reset_index(drop=True).to_parquet(out / f"{name}.parquet", index=False)


def fmt(d: dict, keys) -> str:
    return ", ".join(f"{k} {d[k]:.3f}" if isinstance(d[k], float) else f"{k} {d[k]:,}" for k in keys if k in d)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=["pathology", "radiology"], default="pathology")
    p.add_argument("--selection-dir", required=True, type=Path)
    p.add_argument("--text-dir", required=True, type=Path)
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--multicare-dir", required=True, type=Path, help="Folder holding the image folders (PMC1/...)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--image-model", default=None, choices=list(IMAGE_MODELS))
    p.add_argument("--text-model", default="medcpt", choices=list(TEXT_MODELS))
    p.add_argument("--device", default="cuda", help="cuda, cuda:0, cuda:1 or cpu")
    p.add_argument("--batch-size", type=int, default=256, help="Images and captions per batch")
    p.add_argument("--text-batch-size", type=int, default=64, help="Chunks per batch")
    p.add_argument("--n-jobs", type=int, default=8, help="Image-loading workers")
    p.add_argument("--text-splits", default="graph", help="Splits whose captions and chunks are encoded")
    p.add_argument("--skip", default="", help="Comma list of parts to skip: images, captions, chunks")
    p.add_argument("--no-chunk-titles", action="store_true", help="Encode chunks without the article title")
    p.add_argument("--limit", type=int, default=None, help="Smoke test: only this many items of each kind")
    p.add_argument("--hf-token", default=None, help="Hugging Face token (else HF_TOKEN), needed for CONCH")
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    text_splits = {s.strip() for s in args.text_splits.split(",")}
    t0 = time.time()
    m = args.image_model or ("biomedclip" if args.domain == "radiology" else "quiltnet")
    if args.domain == "radiology":
        image_table = pd.read_parquet(
            args.selection_dir / "radiology_images.parquet",
            columns=["file", "relpath", "case_id", "caption", "image_kind", "image_subtype"],
        ).rename(columns={"image_subtype": "image_modality"})
        case_table = "radiology_cases.parquet"
    else:
        image_table = pd.read_parquet(
            args.selection_dir / "pathology_images.parquet",
            columns=["file", "relpath", "case_id", "caption", "stain_primary", "image_kind"],
        )
        case_table = "pathology_cases.parquet"
    images = image_table
    split = pd.read_parquet(args.split_dir / "image_split.parquet").set_index("file")["split"]
    images["split"] = images["file"].map(split)
    images["caption"] = images["caption"].fillna("")
    images["caption_key"] = images["caption"].map(caption_key)
    if args.limit:
        images = images.groupby("split", group_keys=False).head(args.limit)
    images = images.reset_index(drop=True)
    meta = {"domain": args.domain, "image_model": None, "text_model": None,
            "text_splits": sorted(text_splits), "limit": args.limit,
            "chunk_titles": not args.no_chunk_titles}
    report = [f"# Step 6 data card: {args.domain} embeddings", ""]

    enc = None
    if not {"images", "captions"} <= skip:
        print(f"Loading image-text model {m} ...")
        enc = ImageTextEncoder(m, device=args.device, hf_token=args.hf_token)
        meta["image_model"] = enc.metadata()

    # -- images --------------------------------------------------------------------------------------
    img_emb = None
    if "images" not in skip:
        paths = [str(args.multicare_dir / r) for r in images["relpath"]]
        img_emb, ok = enc.encode_images(paths, batch_size=args.batch_size, num_workers=args.n_jobs)
        table_columns = ["file", "case_id", "split", "image_kind", "caption_key"]
        if args.domain == "radiology":
            table_columns.append("image_modality")
        else:
            table_columns.append("stain_primary")
        table = images[table_columns].copy()
        table["ok"] = ok
        save(out, f"images_{m}", img_emb, table)
        bad = table.loc[~table["ok"], "file"].tolist()
        report += [f"## Images ({enc.spec['name']}, {enc.dim} dimensions)", "",
                   f"- Encoded: {len(table):,} ({', '.join(f'{s} {n:,}' for s, n in table['split'].value_counts().items())})",
                   f"- Unreadable (zero vector, ok=False): {len(bad):,}"
                   + (f" e.g. {', '.join(bad[:5])}" if bad else ""), ""]
    elif (out / f"images_{m}.npy").exists():
        img_emb = np.load(out / f"images_{m}.npy")

    # -- captions (graph split) -------------------------------------------------------------------------
    cap_emb = None
    if "captions" not in skip:
        g = images[images["split"].isin(text_splits) & images["caption"].str.strip().ne("")]
        caps = g.groupby("caption_key", sort=False).agg(caption=("caption", "first"), n_images=("file", "size"))
        caps = caps.reset_index()
        cap_emb = enc.encode_texts(caps["caption"].tolist(), batch_size=args.batch_size)
        caps["chars"] = caps["caption"].str.len()
        save(out, f"captions_{m}", cap_emb, caps[["caption_key", "n_images", "chars"]])
        report += [f"## Captions ({', '.join(sorted(text_splits))} split)", "",
                   f"- Distinct captions encoded: {len(caps):,} (for {int(caps['n_images'].sum()):,} images)", ""]

    # -- chunks (graph split) -------------------------------------------------------------------------
    if "chunks" not in skip:
        chunks = pd.read_parquet(args.text_dir / "chunks.parquet")
        chunks = chunks[chunks["split"].isin(text_splits)]
        if args.limit:
            chunks = chunks.head(args.limit)
        chunks = chunks.reset_index(drop=True)
        titles = None
        if not args.no_chunk_titles:
            cases = pd.read_parquet(args.selection_dir / case_table)
            title_of = cases.set_index("case_id")["title"].to_dict() if "title" in cases else {}
            titles = chunks["case_id"].map(title_of).fillna("").tolist()
        print(f"Loading text model {args.text_model} ...")
        cenc = ChunkEncoder(args.text_model, device=args.device)
        meta["text_model"] = cenc.metadata()
        ch_emb = cenc.encode(chunks["text"].tolist(), titles, batch_size=args.text_batch_size)
        save(out, f"chunks_{args.text_model}", ch_emb, chunks[["chunk_id", "case_id", "first_sent", "last_sent"]])
        same = neighbour_agreement(ch_emb[:5000], chunks["case_id"].values[:5000], k=1)
        report += [f"## Text chunks ({cenc.spec['name']}, {cenc.dim} dimensions)", "",
                   f"- Encoded: {len(chunks):,} chunks of {chunks['case_id'].nunique():,} cases"
                   + (" with the article title" if titles else "")]
        if same:
            report.append(f"- Nearest other chunk is from the same case: {same['agreement']:.1%} "
                          f"(chance {same['chance']:.2%}; a smoke test that related text lands together)")
        report.append("")

    # -- sanity checks ------------------------------------------------------------------------------------
    if img_emb is not None:
        table = pd.read_parquet(out / f"images_{m}.parquet")
        okm = table["ok"].values
        report += ["## Checks", ""]
        if cap_emb is not None:
            caps = pd.read_parquet(out / f"captions_{m}.parquet")
            pos = {k: i for i, k in enumerate(caps["caption_key"])}
            pick = table[okm & table["caption_key"].isin(pos)].drop_duplicates("caption_key")
            pick = pick.sample(min(1000, len(pick)), random_state=0) if len(pick) else pick
            r = cross_modal_recall(img_emb[pick.index.values], cap_emb[[pos[k] for k in pick["caption_key"]]])
            report += ["Image to own caption, among the captions of a random sample of graph images "
                       "(does the shared space work?):", "",
                       f"- {fmt(r, ['n', 'R@1', 'R@5', 'R@10', 'median_rank', 'chance@1'])}", ""]
        if args.domain == "radiology":
            subset = table[okm & (table["split"] == "graph") & table["image_modality"].notna()]
            subset = subset.sample(min(5000, len(subset)), random_state=0) if len(subset) else subset
            agreement = neighbour_agreement(img_emb[subset.index.values], subset["image_modality"].values,
                                            k=10, groups=subset["case_id"].values)
            if agreement:
                report += ["Modality of the 10 nearest images from other cases:", "",
                           f"- Same modality: {agreement['agreement']:.1%} "
                           f"(chance {agreement['chance']:.1%}; {agreement['n']:,} images)", ""]
        else:
            st = table[okm & (table["image_kind"] == "micrograph")
                       & ~table["stain_primary"].isin(UNSPECIFIC_STAINS) & (table["split"] == "graph")]
            st = st.sample(min(5000, len(st)), random_state=0) if len(st) else st
            a = neighbour_agreement(img_emb[st.index.values], st["stain_primary"].values, k=10,
                                    groups=st["case_id"].values)
            if a:
                report += ["Stain of the 10 nearest images from other cases (does the image space separate stains?):",
                           "", f"- Same stain: {a['agreement']:.1%} (chance {a['chance']:.1%}; "
                           f"{a['n']:,} micrographs)", ""]
        graph = table[okm & (table["split"] == "graph")]
        held = table[okm & table["split"].isin(["dev", "test"])]
        best, arg = near_duplicates(img_emb[held.index.values], img_emb[graph.index.values])
        report += ["Dev and test image embeddings against graph image embeddings "
                   "(leakage check; review high similarities as possible split leaks):", ""]
        for thr in (0.95, 0.98):
            report.append(f"- Cosine >= {thr}: {int((best >= thr).sum()):,} of {len(held):,}")
        top = np.argsort(-best)[:10]
        if len(top) and best[top[0]] >= 0.95:
            report += ["", "| Held-out image | Split | Closest graph image | Cosine |", "| --- | --- | --- | ---: |"]
            report += [f"| {held['file'].iat[i]} | {held['split'].iat[i]} | {graph['file'].iat[arg[i]]} | "
                       f"{best[i]:.3f} |" for i in top if best[i] >= 0.95]
        report.append("")

    meta["seconds"] = round(time.time() - t0)
    (out / "encode_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    report.insert(2, f"Domain: {args.domain}. "
                     f"Image-text model: {meta['image_model']['name'] if meta['image_model'] else 'not run'}; "
                     f"text model: {meta['text_model']['name'] if meta['text_model'] else 'not run'}. "
                     f"Vectors are L2-normalised float16."
                     + (f" **Smoke test: limited to {args.limit} per kind.**" if args.limit else ""))
    report.insert(3, "")
    (out / "encode_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
