"""Print the MultiCaRe taxonomy (OWL/XML) as an indented tree under a chosen root."""
import sys, xml.etree.ElementTree as ET
from collections import defaultdict

NS = {"o": "http://www.w3.org/2002/07/owl#"}
path, root_label = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
tree = ET.parse(path).getroot()

labels = {}
for ann in tree.findall("o:AnnotationAssertion", NS):
    prop = ann.find("o:AnnotationProperty", NS)
    if prop is not None and prop.get("abbreviatedIRI") == "rdfs:label":
        iri = ann.find("o:IRI", NS).text
        labels[iri] = ann.find("o:Literal", NS).text

children = defaultdict(list)
for sc in tree.findall("o:SubClassOf", NS):
    cls = sc.findall("o:Class", NS)
    if len(cls) == 2:
        children[cls[1].get("IRI") or cls[1].get("abbreviatedIRI")].append(cls[0].get("IRI") or cls[0].get("abbreviatedIRI"))

by_label = {v: k for k, v in labels.items()}
def show(iri, depth=0):
    print("  " * depth + labels.get(iri, iri))
    for c in sorted(children[iri], key=lambda x: labels.get(x) or x or ""):
        show(c, depth + 1)

if root_label:
    show(by_label[root_label])
else:
    all_children = {c for cs in children.values() for c in cs}
    for r in sorted(set(children) - all_children, key=lambda x: labels.get(x) or x or ""):
        show(r)
