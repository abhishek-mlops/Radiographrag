# PathoGraphRAG

Multimodal Graph RAG over MultiCaRe. The original pipeline is pathology-focused;
the radiology branch is separate and does not change the pathology selection workflow.

An initial radiology branch now supports radiology-case selection, article-level
time splitting, numbered case text and captions, and evidence-quoted LLM extraction.
It preserves the pathology workflow and writes to separate radiology output folders.

## Radiology workflow

The selector requires the released `image_type`, ML, or caption-label modality field
to identify radiology; a radiology word found only by scanning caption text is audited
but does not by itself select a case. Once selected, the case's full text and all its
image types are retained. The selection report also flags conflicting modality signals
for review. When `image_type` and the ML modality both say radiology, a conflicting
caption-derived type does not override them; that caption disagreement remains in the
audit table. Candidates without that agreement are marked unverified. This is a label
resolution rule, not manual image adjudication.

```bash
# If the release has not already been downloaded, keep every image modality:
python scripts/00_download_multicare.py --dest data/raw/multicare --images all

python scripts/01_select_radiology.py \
    --multicare-dir data/raw/multicare \
    --out-dir data/interim/01_radiology

python scripts/02_split.py --domain radiology \
    --selection-dir data/interim/01_radiology \
    --multicare-dir data/raw/multicare \
    --test-from-year 2025 \
    --out-dir data/interim/02_radiology_split

python scripts/04_prepare_text.py --domain radiology \
    --selection-dir data/interim/01_radiology \
    --split-dir data/interim/02_radiology_split \
    --out-dir data/interim/04_radiology_text

python scripts/05_extract_radiology.py \
    --text-dir data/interim/04_radiology_text \
    --split-dir data/interim/02_radiology_split \
    --out-dir data/interim/05_radiology_extract_pilot \
    --splits graph --limit 20

# Step 6: embed radiology images, graph captions and graph text chunks
python scripts/06_encode.py --domain radiology \
    --selection-dir data/interim/01_radiology \
    --text-dir data/interim/04_radiology_text \
    --split-dir data/interim/02_radiology_split \
    --multicare-dir data/raw/multicare \
    --out-dir data/interim/06_radiology_encode --device cuda:0
```

Step 5 expects a local OpenAI-compatible vLLM server (default `http://localhost:8000/v1`)
and caches answers so pilots can be resumed. Begin with a small pilot and inspect
`rejected_facts.parquet` and the extraction results before processing the full library.
The cache fingerprints each case's source text and generation budget, so changed inputs are
re-extracted on resume. A final diagnosis is retained only when at least one exact source quote
is validated; quote verification confirms provenance, not clinical correctness. Parsed model output
is also checked against field types, allowed values, and required/extra-field rules.
Step 6 defaults to BiomedCLIP for radiology images and captions and MedCPT for text chunks.
Use `--limit 2 --image-model toy --text-model toy --device cpu --n-jobs 0` for a quick
plumbing smoke test; toy vectors are only for testing and must not be used for retrieval results.
The encoder writes image, caption and chunk vectors with matching parquet row tables, plus
`encode_meta.json` and `encode_report.md`. Dev/test images are encoded as future queries, but their
captions and text chunks are excluded by default; only graph-split captions and chunks are indexed.
Article-level duplicate image/text groups are kept together across splits. The split
checks exact image and text duplicates; near-duplicate image checking requires a
separately generated image-score file and should be run before freezing a production split.
To revise a frozen radiology split after image encoding, make an image-score parquet with a
`file` column and a sibling `<stem>_embeddings.npy` whose rows match it, then write the revised
split to a new directory. Re-run text preparation and encoding against that split so the graph
and its embeddings use the same split assignment. The initial split is retained unchanged.
The selector can operate from metadata when image files are missing. Check the selection
report's image-file count; visual-model experiments require the image files, and the current
extraction pilot uses text and captions rather than image pixels.

Radiology Step 7 builds a graph with exact-quote provenance for extracted facts:

```bash
python scripts/07_build_radiology_graph.py \
    --selection-dir data/interim/01_radiology \
    --text-dir data/interim/04_radiology_text \
    --split-dir data/interim/02_radiology_split \
    --extract-dir data/interim/05_radiology_extract_pilot \
    --encode-dir data/interim/06_radiology_encode \
    --out-dir data/interim/07_radiology_graph
```

The graph report includes extraction coverage. A 20-case pilot graph is useful for validating
the plumbing, not as a full knowledge base or a clinical-quality benchmark.

Radiology hybrid retrieval is prototyped in `pathographrag/radiology_retrieval.py`. It combines
structured imaging-finding similarity, BM25, MedCPT chunk similarity, and BiomedCLIP image similarity;
only graph cases with a source-verified final diagnosis are eligible. It returns cited imaging facts
with each candidate. Ranking quality has not been evaluated because the radiology dev/test benchmark
is not yet available. The current graph has only 17 diagnosed cases, so do not treat its results as
clinical recommendations.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Run step 1

### 1. Get the data

Option A, download with this repo's script (recommended). It fetches the newest Zenodo
version, checks md5 sums, and with `--images pathology` keeps only pathology-candidate
images on disk:

```bash
python scripts/00_download_multicare.py --dest data/raw/multicare --images pathology
```

The nine image zips (about 2.9 GB in total) are still downloaded one at a time, but each is
deleted after its pathology images are extracted. Re-running only downloads zips that hold
wanted images not yet on disk. Use `--images none` for tables only, or
`--images all` to keep every image.

Option B, you already ran multiversity's `MedicalDatasetCreator(directory=...)`: skip the
download and point step 1 at `<directory>/whole_multicare_dataset`.

### 2. Pilot on about 1,000 articles

```bash
python scripts/01_select_pathology.py \
    --multicare-dir data/raw/multicare \
    --out-dir data/interim/01_pathology_pilot \
    --pilot-articles 1000
```

### 3. Full run

```bash
python scripts/01_select_pathology.py \
    --multicare-dir data/raw/multicare \
    --out-dir data/interim/01_pathology
```

On a synthetic release of full size (96K cases, 140K images) this takes about 40 seconds and
1.2 GB of memory on one process; most of it is caption relabelling, which `--n-jobs 8`
spreads across processes.

Useful flags: `--keep-tiers A,B,C,D` to include conflicting images, `--require-image-files`
to drop images whose file is missing, `--copy-images` to copy kept images into the output
folder, `--no-check-files` if images are not downloaded yet, `--no-caption-recovery` to use the
released caption labels only.

### On Google Colab

```python
!git clone <your-repo-url> pathographrag   # or upload the folder
%cd pathographrag
!pip install -q -r requirements.txt
!python scripts/00_download_multicare.py --dest /content/multicare --images pathology
!python scripts/01_select_pathology.py --multicare-dir /content/multicare --out-dir /content/01_pathology
```

## What step 1 produces

| File | One row per | Contents |
| --- | --- | --- |
| `pathology_images.parquet` | Kept pathology image | Tier, stains, caption, labels, text references, undivided flag, licence, file found |
| `pathology_cases.parquet` | Case with at least one kept image | Case text, age, gender, article year, image counts, stains present, has radiology |
| `pathology_articles.parquet` | Article of those cases | PMCID, DOI, title, journal, year, licence, keywords, MeSH |
| `companion_images.parquet` | Non-pathology image of a kept case | Radiology and other images, for later radiology–pathology links |
| `excluded_images.parquet` | Rejected candidate | Same columns plus `exclusion_reason` |
| `pathology_files.txt` | Kept image | Relative path, e.g. `PMC1/PMC10/<file>.webp` |
| `stats.json`, `ingest_report.md` | — | Data card: counts by tier, stain, source, licence, year |

## How images are selected

MultiCaRe gives two labels per image: caption-based labels
(`gt_labels_for_semisupervised_classification`, 90 to 96% correct in the authors' review) and
ML labels (`image_type`, `ml_labels_for_supervised_classification`, 70 to 78% correct). About
half of the ML errors were a wrong parent class, such as a skin photo labelled as pathology.

**Recovering emptied caption labels.** Before release, the authors' pipeline
(`MulticareCreator._filter_by_incompatibilities`) empties an image's caption labels whenever
caption and ML labels together name more than one image type, more than one subtype (stains
included) or more than one body region. Conflicting images therefore reach us with no caption
evidence, which is why the released labels alone give zero tier B and D images. Step 1 re-runs
the authors' caption labeller on every caption, with their 1,419 hand-annotated n-grams and the
same matching rules (`pathographrag/caption_labels.py`), and uses the recovered labels wherever
the released ones were emptied. `caption_evidence` records whether an image's caption evidence
is `released`, `recovered` or `none`.

**Fidelity check.** On images whose released caption labels survived, the data card reports how
often the re-run labeller reproduces the released image type. It should be high; if it is not,
the recovered labels should not be trusted and `--no-caption-recovery` restores the
released-labels-only behaviour.

Each candidate gets a tier from its caption evidence and ML label:

| Tier | Rule | Default |
| --- | --- | --- |
| A agree | Caption and ML both say pathology | Kept |
| B caption only | Caption says pathology, ML says another type | Kept |
| C ML only, no caption type | ML says pathology, caption names no image type | Kept |
| D ML only, conflict | ML says pathology, caption names another type | Excluded |

A caption stain label (e.g. `h&e`) implies pathology even if `pathology` itself is missing.
`caption_mixed_types` flags captions that name pathology and another type at once (for example a
figure legend covering a photo and a micrograph).

**Stains** come from the 16 pathology classes of the MCR_TX taxonomy: h&e, immunostaining
(with children ihc and immunofluorescence), fish, papanicolaou, giemsa, gram, pas, congo_red,
masson_trichrome, methenamine_silver, methylene_blue, alcian_blue, acid_fast and van_gieson.
Only the most specific label is kept (ihc rather than immunostaining). Caption stain labels
win over ML ones; `stain_conflict` marks images where the two disagree. The reduced ML
taxonomy stops at immunostaining, so ihc versus immunostaining is not counted as a conflict.

`resolved_image_type` uses the same caption-first rule for every image, and is what the case
summaries and companion images use.

## After the real run, check the data card for

- **Pathology share.** Pathology should be roughly a fifth of all images (20% of v2.1).
- **Fidelity check.** Share of released image types the re-run labeller reproduces.
- **Tier sizes by caption evidence.** How many tier B and D images exist only because of recovered labels.
- **Stain `unknown` share.** Images where no stain could be read from either label.
- **Image files found.** Should equal kept images when `--images pathology` was used.
- **Release version.** `_zenodo_record.json` records the exact version, so pin that record id in your methods. The repository README now describes a v3 with 98,000+ cases and 139,000+ images, while the 2025 paper describes v2.1 with 93,816 cases and 130,791 images.
- **Licences.** The repository README now states CC0 for the dataset as a whole; the paper states CC BY-NC-SA. Source articles carry their own licences (CC BY, CC BY-NC, CC BY-NC-SA, CC0). Check the per-image `license` column before any redistribution.

## Notes on the multiversity package (v2.0.8)

This repo reads the release files directly instead of using `MedicalDatasetCreator.create_dataset`,
because reading its source showed three problems:

- `split_during_preprocessing` is set to True when the file name contains `undivided`, which is
  the opposite of its meaning. Use `is_undivided` here instead.
- A `caption` filter without `'operator': 'any'` or `'none'` raises a NameError (`caption_substrings`
  is undefined), and `keywords` or `mesh_terms` filters raise a NameError (`dct` in `_get_term_matches`).
- The default `label_filter_column='both'` joins caption and ML labels, so a `pathology` label
  filter also returns tier-D images.

Separately, the release itself empties conflicting caption labels (see "Recovering emptied
caption labels" above); this is a design choice of the dataset, not a bug.

## Tests

```bash
python -m pytest -q tests
```

The tests build a tiny fake release in the real file formats (struct and list-of-struct
parquet columns, stringified list cells, `PMC1/PMC10/` folders, PMC zips) with one image per
edge case. They also serve it through a local fake Zenodo API to test downloading, md5 checks
and pathology-only extraction, and check the caption labeller's matching rules (blockers,
longest match, negation, whole-token matching). They pass on Python 3.10 and 3.13 with pandas
2.2 and 3.0.

## Tools

`tools/dump_taxonomy.py` prints any branch of the MCR_TX taxonomy from the OWL file shipped in
multiversity:

```bash
python tools/dump_taxonomy.py <site-packages>/multiversity/data/GT_MCR_TX_input_format.owx pathology
```

`tools/build_caption_resources.py` regenerates `pathographrag/resources/` (the annotated
n-grams and the label-to-image-type map) from an installed multiversity package. multiversity
is CC0 1.0, so these files are vendored here.
