"""Step 4: split case texts into sentences and chunks, and link figure mentions to images.

The sentence splitter is rule-based and tuned for case reports: it does not
break after common abbreviations (Fig., e.g., Dr., approx.), species names
(S. aureus), decimals or initials.
"""
from __future__ import annotations

import re

import pandas as pd

ABBREVIATIONS = {
    "fig", "figs", "e.g", "i.e", "eg", "ie", "vs", "dr", "drs", "mr", "mrs", "ms", "prof", "approx", "no", "nos",
    "al", "ca", "cf", "resp", "ref", "refs", "vol", "pp", "st", "mt", "ft", "inc", "ltd", "co", "jr", "sr", "dept",
    "univ", "temp", "max", "min", "mag", "orig", "spp", "sp", "var", "subsp", "pt", "pts", "hr", "hrs", "wk", "wks",
    "mo", "mos", "yr", "yrs", "y.o", "b.i.d", "t.i.d", "q.d", "p.o", "i.v", "i.m", "s.c", "approx", "est", "tab",
    "abs", "neg", "pos", "ant", "post", "lat", "med", "sup", "inf", "rt", "lt", "bil", "diag", "hx", "dx", "tx", "sx",
}
_END = re.compile(r"([.!?])(\s+)(?=[\"'(\[]?[A-Z0-9])")
_PARA = re.compile(r"\n\s*\n")


def _ends_with_abbreviation(text: str, pos: int) -> bool:
    """True when the period at text[pos] closes an abbreviation or an initial."""
    m = re.search(r"([A-Za-z][A-Za-z.]*)$", text[:pos])
    if not m:
        return False
    word = m.group(1).lower().rstrip(".")
    if word in ABBREVIATIONS:
        return True
    if len(word) == 1 and m.group(1).isalpha() and m.group(1).isupper():
        return True       # initial or genus abbreviation: "J. Smith", "S. aureus"
    return False


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Character spans (start, end) of the sentences in text."""
    if not isinstance(text, str) or not text.strip():
        return []
    spans, start = [], 0
    blocks = []
    last = 0
    for m in _PARA.finditer(text):
        blocks.append((last, m.start()))
        last = m.end()
    blocks.append((last, len(text)))
    for b0, b1 in blocks:
        block = text[b0:b1]
        start = 0
        for m in _END.finditer(block):
            if m.group(1) == "." and _ends_with_abbreviation(block, m.start(1)):
                continue
            end = m.end(1)
            if block[start:end].strip():
                spans.append((b0 + start, b0 + end))
            start = m.end(2)
        if block[start:].strip():
            spans.append((b0 + start, b0 + len(block.rstrip())))
    # trim leading whitespace inside spans
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        if s < e:
            out.append((s, e))
    return out


def make_chunks(sentences: list[str], max_words: int = 110, max_sentences: int = 5) -> list[tuple[int, int]]:
    """Group consecutive sentences into chunks; returns (first, last) sentence indexes (0-based, inclusive)."""
    chunks, first, words = [], 0, 0
    for i, s in enumerate(sentences):
        w = len(s.split())
        if i > first and (words + w > max_words or i - first >= max_sentences):
            chunks.append((first, i - 1))
            first, words = i, 0
        words += w
    if sentences:
        chunks.append((first, len(sentences) - 1))
    return chunks


def find_mentions(text: str, mention: str) -> list[int]:
    """Start offsets of mention in text (exact first, then case-insensitive)."""
    if not mention:
        return []
    hits = [m.start() for m in re.finditer(re.escape(mention), text)]
    if not hits:
        hits = [m.start() for m in re.finditer(re.escape(mention), text, re.IGNORECASE)]
    return hits


def prepare_cases(cases: pd.DataFrame, images: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """cases: case_id, case_text (+ split); images may include captions and figure mentions."""
    sent_rows, chunk_rows, ref_rows, caption_rows = [], [], [], []
    split_of = cases.set_index("case_id")["split"] if "split" in cases else None
    spans_by_case = {}
    for cid, text in zip(cases["case_id"], cases["case_text"]):
        text = text if isinstance(text, str) else ""
        spans = split_sentences(text)
        spans_by_case[cid] = (text, spans)
        sents = [text[s:e] for s, e in spans]
        for k, ((s, e), t) in enumerate(zip(spans, sents), 1):
            sent_rows.append({"case_id": cid, "sent_id": k, "start": s, "end": e, "text": t})
        for n, (a, b) in enumerate(make_chunks(sents), 1):
            chunk_rows.append({"chunk_id": f"{cid}#c{n}", "case_id": cid, "first_sent": a + 1, "last_sent": b + 1,
                               "text": " ".join(sents[a:b + 1])})
    caption_number: dict[str, int] = {}
    captions = images["caption"] if "caption" in images else pd.Series([""] * len(images), index=images.index)
    for f, cid, subs, caption in zip(images["file"], images["case_id"], images["case_substring"], captions):
        text, spans = spans_by_case.get(cid, ("", []))
        caption = caption if isinstance(caption, str) else ""
        if caption.strip():
            caption_number[cid] = caption_number.get(cid, 0) + 1
            caption_rows.append({
                "case_id": cid, "caption_id": caption_number[cid], "file": f, "text": caption.strip(),
            })
        mentions = [m for m in (list(subs) if subs is not None else []) if isinstance(m, str) and m.strip()]
        if not mentions:
            ref_rows.append({"file": f, "case_id": cid, "mention": None, "sent_id": None, "resolved": False})
            continue
        for mention in mentions:
            offs = find_mentions(text, mention)
            sids = sorted({k for o in offs for k, (s, e) in enumerate(spans, 1) if s <= o < e})
            if not sids:
                ref_rows.append({"file": f, "case_id": cid, "mention": mention, "sent_id": None, "resolved": False})
            for k in sids:
                ref_rows.append({"file": f, "case_id": cid, "mention": mention, "sent_id": k, "resolved": True})
    out = {
        "sentences": pd.DataFrame(sent_rows, columns=["case_id", "sent_id", "start", "end", "text"]),
        "chunks": pd.DataFrame(chunk_rows, columns=["chunk_id", "case_id", "first_sent", "last_sent", "text"]),
        "image_refs": pd.DataFrame(ref_rows, columns=["file", "case_id", "mention", "sent_id", "resolved"]),
        "captions": pd.DataFrame(caption_rows, columns=["case_id", "caption_id", "file", "text"]),
    }
    if split_of is not None:
        for k in out:
            out[k]["split"] = out[k]["case_id"].map(split_of)
    out["image_refs"]["sent_id"] = out["image_refs"]["sent_id"].astype("Int64")
    return out
