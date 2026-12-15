"""Recover raw caption labels the way the MultiCaRe authors produced them.

MultiCaRe's released caption labels (gt_labels_for_semisupervised_classification)
went through a final reconciliation step (MulticareCreator._filter_by_incompatibilities):
whenever caption and ML labels together named more than one image type, more than
one subtype (stains included) or more than one body region, the whole caption
label list was emptied. Those images reach us with no caption evidence at all.

This module re-runs the authors' caption labeller (multiversity CaptionLabeler)
with their 1,419 hand-annotated n-grams to recover what the caption said. The
matching rules are copied from multiversity 2.0.8:

* caption and n-grams are lower-cased;
* an occurrence counts only if the characters around it are non-alphanumeric and
  are not the first or last character of any annotated n-gram;
* after a hit (or a rejected hit) the search resumes at the end of that hit;
* overlapping hits are resolved left to right, keeping the longest at each start
  (first in n-gram order on ties), so 'slit lamp photograph' beats 'photograph';
* '_LABEL_BLOCKER' and '_assertion_absent' are dropped, and an absent-assertion
  word removes 'mass', 'benign' and 'malignant'.

The authors' anatomy/laterality requirement checks are not applied: they only
touch region labels, never image types or stains, which are all we use here.
"""
from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import multicare_schema as S

RESOURCES = Path(__file__).resolve().parent / "resources"
BLOCKER = "_LABEL_BLOCKER"
ABSENT = "_assertion_absent"
ABSENT_GROUP = {"mass", "benign", "malignant"}


class CaptionRelabeler:
    def __init__(self, ngram_csv: Path | None = None, label_map_json: Path | None = None):
        ngram_csv = Path(ngram_csv or RESOURCES / "caption_ngrams.csv")
        label_map_json = Path(label_map_json or RESOURCES / "label_map.json")
        with open(ngram_csv, newline="", encoding="utf-8") as fh:
            rows = [(r["ngram"], tuple(r["labels"].split("|"))) for r in csv.DictReader(fh)]
        # boundary characters come from the original (not lower-cased) n-grams, as in multiversity
        self._key_edges = {c for k, _ in rows for c in (k[0], k[-1])}
        self._keys = [(k.lower(), labs) for k, labs in rows if k]
        self.label_map = json.loads(label_map_json.read_text(encoding="utf-8"))["labels"]

    def _is_boundary(self, ch: str) -> bool:
        return (not ch.isalnum()) and ch not in self._key_edges

    def matches(self, caption) -> list[tuple[str, tuple[str, ...]]]:
        """The caption phrases that were kept after overlap resolution, with their labels."""
        if caption is None or (isinstance(caption, float) and math.isnan(caption)):
            return []
        text = str(caption).lower()
        n = len(text)
        hits = []  # (start, end, order, labels)
        for order, (key, labs) in enumerate(self._keys):
            start = text.find(key)
            while start != -1:
                end = start + len(key)
                if (start == 0 or self._is_boundary(text[start - 1])) and (end == n or self._is_boundary(text[end])):
                    hits.append((start, end, order, labs))
                start = text.find(key, end)
        by_start: dict[int, list] = {}
        for h in hits:
            by_start.setdefault(h[0], []).append(h)
        chosen_hits = []
        last_end = 0
        for start in sorted(by_start):
            if start < last_end:
                continue
            cands = by_start[start]
            best_end = max(h[1] for h in cands)
            chosen = min((h for h in cands if h[1] == best_end), key=lambda h: h[2])
            chosen_hits.append((text[chosen[0]:chosen[1]], chosen[3]))
            last_end = best_end
        return chosen_hits

    def raw_labels(self, caption) -> list[str]:
        """Caption labels before the release's reconciliation step."""
        labels: set[str] = set()
        for _phrase, labs in self.matches(caption):
            labels.update(labs)
        labels.discard(BLOCKER)
        if ABSENT in labels and labels & ABSENT_GROUP:
            labels -= ABSENT_GROUP | {ABSENT}
        labels.discard(ABSENT)
        return sorted(labels)

    def types_and_stains(self, labels) -> tuple[list[str], list[str]]:
        """Image types and stain classes implied by a list of caption labels."""
        types, stains = set(), set()
        for lab in labels:
            entry = self.label_map.get(lab)
            if entry is None:  # a taxonomy label (released lists hold these directly)
                if lab in S.IMAGE_TYPES:
                    types.add(lab)
                if lab in S.STAIN_CLASSES:
                    stains.add(lab)
                    types.add("pathology")
                continue
            types.update(entry["image_types"])
            stains.update(entry["stains"])
        return sorted(types), sorted(stains)


@lru_cache(maxsize=1)
def default_relabeler() -> CaptionRelabeler:
    return CaptionRelabeler()


def _label_chunk(captions):
    rl = default_relabeler()
    return [rl.raw_labels(c) for c in captions]


def relabel_captions(captions, n_jobs: int = 1, chunk: int = 2000) -> list[list[str]]:
    """Raw caption labels for many captions, optionally across processes."""
    captions = list(captions)
    if n_jobs <= 1 or len(captions) < 2 * chunk:
        return _label_chunk(captions)
    parts = [captions[i:i + chunk] for i in range(0, len(captions), chunk)]
    # 'spawn' avoids fork-in-a-threaded-process deadlocks (e.g. Jupyter, servers)
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as pool:
        return [labels for part in pool.map(_label_chunk, parts) for labels in part]
