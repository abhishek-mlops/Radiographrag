#!/usr/bin/env python3
"""Build the caption-labelling resources vendored in pathographrag/resources/.

Source: the multiversity package (CC0 1.0), which holds the MultiCaRe authors'
hand-annotated caption n-grams and the MCR_TX taxonomy.

    pip install multiversity --no-deps
    python tools/build_caption_resources.py            # finds the installed package
    python tools/build_caption_resources.py <path to multiversity/>

Writes:
    caption_ngrams.csv  annotated n-grams in the original order (order matters for ties)
    label_map.json      every caption label and taxonomy class -> image types and stains it implies
"""
import csv
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathographrag import multicare_schema as S  # noqa: E402

NS = {"o": "http://www.w3.org/2002/07/owl#"}
OUT = Path(__file__).resolve().parents[1] / "pathographrag" / "resources"


def find_package_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    spec = importlib.util.find_spec("multiversity")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("multiversity is not installed; pip install multiversity --no-deps, or pass its folder")
    return Path(list(spec.submodule_search_locations)[0])


def parse_taxonomy(owx: Path):
    root = ET.parse(owx).getroot()
    iri = lambda e: e.get("IRI") or e.get("abbreviatedIRI")  # noqa: E731
    labels = {}
    for a in root.findall("o:AnnotationAssertion", NS):
        p = a.find("o:AnnotationProperty", NS)
        if p is not None and p.get("abbreviatedIRI") == "rdfs:label":
            labels[a.find("o:IRI", NS).text] = a.find("o:Literal", NS).text
    name = lambda e: labels.get(iri(e), iri(e))  # noqa: E731
    parents, maps_to = {}, {}
    for ax in root.findall("o:SubClassOf", NS):
        sub, sup = list(ax)[0], list(ax)[1]
        if sup.tag.endswith("}Class"):
            parents.setdefault(name(sub), []).append(name(sup))
        elif sup.tag.endswith("}ObjectSomeValuesFrom"):  # preprocessing/postprocessing class -> taxonomy class
            maps_to.setdefault(name(sub), []).extend(name(c) for c in sup if c.tag.endswith("}Class"))
    return parents, maps_to, set(labels.values())


def ancestors(label, parents):
    seen, stack = set(), [label]
    while stack:
        for p in parents.get(stack.pop(), []):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def main():
    pkg = find_package_dir(sys.argv[1] if len(sys.argv) > 1 else None)
    ngram_csv = pkg / "data" / "annotated_ngrams.csv"
    parents, maps_to, taxonomy_labels = parse_taxonomy(pkg / "data" / "GT_MCR_TX_input_format.owx")

    rows, all_labels = [], set()
    with open(ngram_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            labs = [r[c] for c in ("label_1", "label_2", "label_3") if r.get(c)]
            if labs and r["ngram"]:
                rows.append({"ngram": r["ngram"], "labels": "|".join(labs)})
                all_labels.update(labs)

    # every n-gram label and every taxonomy class, so released label lists resolve too
    label_map = {}
    for lab in sorted(all_labels | {t for t in taxonomy_labels if t}):
        targets = [lab] + maps_to.get(lab, [])
        types, stains = set(), set()
        for t in targets:
            family = {t} | ancestors(t, parents)
            types |= family & set(S.IMAGE_TYPES)
            if t in S.STAIN_CLASSES:
                stains.add(t)
        label_map[lab] = {"image_types": sorted(types), "stains": sorted(stains)}

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "caption_ngrams.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ngram", "labels"])
        w.writeheader()
        w.writerows(rows)
    version = "unknown"
    for d in pkg.parent.glob("multiversity-*.dist-info"):
        version = d.name[len("multiversity-"):-len(".dist-info")]
    (OUT / "label_map.json").write_text(json.dumps(
        {"source": f"multiversity {version} (CC0 1.0): data/annotated_ngrams.csv, data/GT_MCR_TX_input_format.owx",
         "labels": label_map}, indent=1), encoding="utf-8")
    multi = {k: v["image_types"] for k, v in label_map.items() if len(v["image_types"]) > 1}
    print(f"{len(rows)} annotated n-grams, {len(label_map)} labels; labels with >1 image type: {multi or 'none'}")


if __name__ == "__main__":
    main()
