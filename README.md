# PathoGraphRAG

Multimodal Graph RAG over the pathology subset of MultiCaRe. This repository currently covers
**offline step 1** (ingest MultiCaRe and select the pathology subset), **step 2** (split it
into graph, dev and test sets without leakage), **step 4** (text preparation), **step 5**
(LLM extraction of markers, findings and diagnoses), **step 6** (embeddings), **step 7** (the case
graph), **step 8** (Neo4j), **step 9** (the masked-diagnosis benchmark), **step 10** (retrieval of
similar past cases, scored without an LLM), **step 11** (cited answers with and without retrieval) and
**step 12** (an LLM judge for the answers, checked against the hand-filled sheets).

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

### Image check (recommended)

A manual review of 160 candidates showed that the label-based tiers alone keep many charts,
scans and clinical photos. The image check looks at the pixels: BiomedCLIP (open weights,
trained on PubMed Central figures) matches every candidate image to the closest of eight image
kinds (micrograph, gross specimen, chart, radiology, endoscopy, clinical photo, ophthalmic,
electrography). Nothing is trained, so the reviewed images remain a fair test set.

```bash
pip install -r requirements-gpu.txt            # pins torch 2.3.1 so it is not replaced
python3.10 scripts/01a_score_images.py --multicare-dir data/raw/multicare \
    --out data/interim/image_scores.parquet --device cuda:0 --n-jobs 8
python3.10 scripts/01_select_pathology.py --multicare-dir data/raw/multicare \
    --out-dir data/interim/01_pathology --image-scores data/interim/image_scores.parquet --n-jobs 8
python3.10 tools/evaluate_selection.py --review review_sample_1.csv \
    --selection-dir data/interim/01_pathology --multicare-dir data/raw/multicare --out-dir data/interim/01_eval
```

The first run downloads the model (about 800 MB) from Hugging Face into `~/.cache/huggingface`;
set `HF_HOME=/some/larger/disk` first if your home quota is small. Scoring writes the kind
probabilities, the chosen kind and BiomedCLIP image embeddings (reusable later as a retrieval
baseline).

With `--image-scores`, step 1 uses these rules:

| Tier | Kept when |
| --- | --- |
| A | The image looks like a micrograph or gross specimen, or the caption has explicit microscopy wording (a stain, "×200", "micrograph", "histology") |
| B | Never (0 of 40 reviewed were micrographs); `--rescue-b` keeps those the image check calls micrographs |
| C, D | The image looks like a micrograph or gross specimen |

Gross specimens are kept as `image_kind = gross` with no stain; `--drop-gross` excludes them.
Without `--image-scores`, step 1 keeps tiers A and C by default.

`tools/evaluate_selection.py` compares the decisions with the manual verdicts (precision,
recall, per-tier table, `disagreements.html`) and writes a blinded sheet: images the selection
kept and images the image check dropped, shuffled, shown without any labels. Fill
`blind_review.csv`, then score it:

```bash
python3.10 tools/evaluate_selection.py --score-blind data/interim/01_eval/blind_review.csv \
    --blind-key data/interim/01_eval/blind_key.csv
```

## What step 1 produces

| File | One row per | Contents |
| --- | --- | --- |
| `pathology_images.parquet` | Kept pathology image | Tier, image kind and probabilities, stains, caption, labels, text references, undivided flag, licence, file found |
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

These are the defaults without the image check; tier B is no longer kept by default after the
manual review (see "Image check" above for the rules with it).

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

## Step 2: graph / dev / test split

```bash
python3.10 scripts/02_split.py --selection-dir data/interim/01_pathology \
    --image-scores data/interim/image_scores.parquet --multicare-dir data/raw/multicare \
    --out-dir data/interim/02_split
```

- **Unit of split: article groups.** All cases and images of an article go to the same split.
  Articles that share a duplicate image (byte-identical file, or a BiomedCLIP near-duplicate
  with cosine ≥ 0.97 confirmed by a 64-bit pixel hash within distance 10) or an identical case
  text (at least 200 characters) are merged into one group first, so a test case can never
  retrieve its own figure or narrative from the graph.
- **Test: the most recent articles** (about 10%). With `--test-from-year auto`, test takes every
  article after a boundary year plus a random share of that year; every test article is from the
  boundary year or later, except older articles pulled in through a duplicate group (counted in
  the data card). `--test-from-year 2025` instead takes every article from 2025 on: choose it so
  test articles post-date the training cutoff of the LLM you will use.
- **Dev: a random 10%** of the remaining groups, for tuning. **Graph: the rest.** Dev and test
  cases never enter the graph.
- **Frozen.** The script refuses to overwrite an existing split without `--force`, and writes
  `split_manifest.json` with its parameters and the md5 of its inputs.

Outputs in the out-dir: `article_split.parquet`, `case_split.parquet`, `image_split.parquet`
(join on pmcid, case_id or file), `groups.parquet`, `duplicate_pairs.csv`,
`duplicates_review.html` (side-by-side pairs to eyeball), `split_report.md` and
`split_stats.json` (sizes, year table, duplicate counts, stain and image-kind balance).

## Step 4: text preparation

```bash
python3.10 scripts/04_prepare_text.py --selection-dir data/interim/01_pathology \
    --split-dir data/interim/02_split --out-dir data/interim/04_text
```

Splits every case into numbered sentences (a rule-based splitter that does not break after
"Fig.", "e.g.", "Dr.", species names or decimals), groups them into retrieval chunks of up to
five sentences, and links each image's figure mentions (e.g. "(Figure 2B)") to the sentences
that contain them. Outputs `sentences.parquet`, `chunks.parquet`, `image_refs.parquet`.

## Step 5: LLM extraction

Needs an OpenAI-compatible server (vLLM) with the generator model; default
`http://localhost:8000/v1` and `Qwen/Qwen2.5-14B-Instruct`.

```bash
# pilot: 200 captions and 200 cases, to check speed and output
python3.10 scripts/05_extract.py --selection-dir data/interim/01_pathology \
    --text-dir data/interim/04_text --split-dir data/interim/02_split \
    --out-dir data/interim/05_extract --limit 200
# full run: same command without --limit (resumable)
```

- **Captions** (one request per distinct caption): markers with result (positive, negative,
  equivocal, not stated), extent and percent; stains named; microscopic findings; diagnosis,
  site and magnification; whether the caption describes another modality.
- **Cases** (one request per case, as numbered sentences): final diagnosis, whether it is stated,
  the sentences that state it (hidden later to build benchmark questions), how it was
  established, differentials, primary site, markers and findings with sentence numbers.
- **Grounding:** every marker keeps the quote that states it. `quote_match` is `exact` when the
  quote occurs in the source (ignoring case, unicode dashes and minus signs, and hyphens inside
  words, so "S-100" = "S100"), `approximate` when at least 80% of its words do, else `none`.
  Case quotes are checked in the cited sentence and, failing that, in the whole case text.
- **Normalisation:** marker names map to one canonical name
  (`pathographrag/resources/marker_synonyms.json`, extendable; CD and CK numbers by pattern).
  Clone names in brackets and ISH words are removed ("PD-L1 (22C3)" → PD-L1, "HER2 FISH" → HER2).
  Each marker gets a `marker_type`: `ihc`, `ish` or `histochemical` (special stains such as PAS,
  GMS, Congo red, Masson trichrome, MGG, Ziehl-Neelsen, kept because "PAS positive" is evidence).
- **Dropped entries** go to `*_dropped_markers.parquet` with the reason, not into the marker
  tables: a special stain named without a result; a diagnosis, organism, structure or sentence
  given as a marker ("squamous cell carcinoma", "insulinoma", "tumour cells"); placeholder or
  generic names ("not_stated", "fluorescence", "T-cell markers"); lab tests on blood, serum, urine
  or CSF (`lab_test`: autoantibodies, ELISA, serum and urine levels, metanephrines, lupus
  anticoagulant); results whose quote is not in the text at all (likely invented); and exact
  duplicates. Molecular results (mutations, fusions, 1p/19q co-deletion, or a gene name quoted
  with "mutation" or "sequencing") are kept with `marker_type` `molecular`.
- **Diagnosis sentences** (`pathographrag/diagnosis.py`): the model's tags are checked against the
  diagnosis. Tags that only give evidence (marker results, imaging, margins) are left visible
  (`diagnosis_sentences_removed`); any other sentence that names the diagnosis is added
  (`diagnosis_mentions`). The benchmark hides `mask_sentences`, the union. A sentence names the
  diagnosis through
  - an abbreviation, matched only in capitals and never a marker name or a common clinical
    abbreviation (CT, MRI, ER ...): written in the diagnosis ("(KHE)", "COF"); its initials of three
    letters or more (TTP, PCOC; SCC for anal squamous cell carcinoma); one the text defines, as
    "long form (SF)" or "SF (long form)" (Schwartz-Hearst algorithm), including a more specific form
    ("intrahepatic cholangiocarcinoma (ICC)" for cholangiocarcinoma); or one from a lexicon of
    about 120 disease abbreviations often used undefined (HCC, MM, HLH, AIP, TB, GPA ...);
  - or its words: of the distinctive words of the core of one part (the text before "of", "with",
    "in", "including" ...; a leading "coexistence of" is skipped), 1 of 1, 2 of 2 or 3, then more
    than half, including its head noun ("tumour" in "solitary fibrous tumour"). A part that would
    reduce to a broad head such as "carcinoma" keeps its modifiers ("poorly differentiated thyroid
    carcinoma"). Parts are split at ";", "," and at "and"/"with" between two diseases.
  Words are compared without accents (Schönlein = Schonlein), with British/American folding, without
  plural -s, organism and disease forms as one word (Leishmania ~ leishmaniasis), and long words one
  typo apart as one word (angiomyoiipoma). "P. marneffei" counts as Penicillium marneffei.
- **Benchmark eligibility** (`benchmark_eligible`): the model says the final diagnosis is stated,
  the text names it, and the patient is human. `veterinary` is decided from the patient's
  introduction in the first sentences ("a 6-year-old spayed female Labrador" vs "a 6-year-old boy",
  so a kitten as the source of tinea does not count), else two or more veterinary words (spayed,
  breed, owner, feline ...). `pathology_based` marks diagnoses established by
  histopathology, cytology or molecular tests, so results can also be reported for those alone.
- **Null strings:** the model's "null", "none" or "n/a" strings become real nulls. Caption stain and
  technique names get one spelling (`stains`: H&E, PAS, GMS, IHC, IF, FISH ...; the model's wording
  is in `stains_mentioned`).
- **Post-processing only:** all of the above runs on the cached answers, so after changing these
  rules, re-running the script takes minutes and sends no requests.
- **Diagnosis basis** is normalised to histopathology, cytology, molecular, imaging, laboratory,
  clinical or other; the model's wording is kept in `diagnosis_basis_raw`.
- **Structured output:** the client probes which JSON-schema mechanism the server supports
  (`response_format`, `structured_outputs`, `guided_json`, or schema-in-prompt), then confirms it
  with each task's real prompt, a real item and the task's token budget (800 for captions, 3,000
  for cases). Modes it skipped, and why, are listed in the data card; the mode is also stored
  with each cached answer. A probe answer cut off at the token limit does not count against a
  mode (the item is just long), and a resumed run keeps the mode of its cached answers without
  probing. Temperature 0, fixed seed.
- **Context window:** `max_tokens` is capped so prompt plus answer fit the server's
  `max_model_len` (read from `/v1/models`); if the server still reports the context exceeded, the
  request is retried once with the server's own token count. Answers cut off at the token limit
  are retried with twice the tokens while there is room.
- **Resumable:** answers are cached in `cache/*.jsonl`; re-running skips finished items,
  retries failed ones, and re-runs everything if a prompt or schema changes.

Outputs: `caption_extraction.parquet`, `image_markers.parquet`, `caption_dropped_markers.parquet`,
`case_extraction.parquet`, `case_markers.parquet`, `case_findings.parquet`,
`case_dropped_markers.parquet`, `extract_report.md` (errors grouped by message, quote match
levels, dropped entries by reason, and how many test cases state a final diagnosis, i.e. are
usable for the benchmark).

### Inspecting a run

```bash
python3.10 tools/inspect_extraction.py --extract-dir data/interim/05_extract \
    --text-dir data/interim/04_text --selection-dir data/interim/01_pathology
```

Writes `05_extract/inspect.md`: every error with its item; marker quotes not found or only
approximately found, next to the sentence the model cited; dropped entries by reason; the
diagnosis-sentence check (tags left visible, sentences added to the mask, diagnoses not found in
the text, veterinary cases); model wording → normalised diagnosis basis; marker names not yet in
the synonym list; and sample cases (diagnosis, what is masked, markers) and captions. Everything
about diagnoses and the samples comes from graph and dev only.

### Validating marker extraction

```bash
python3.10 tools/marker_review.py sample --extract-dir data/interim/05_extract \
    --selection-dir data/interim/01_pathology --out data/interim/05_review/marker_review.csv
# edit the 'corrected' column, then:
python3.10 tools/marker_review.py score --review data/interim/05_review/marker_review.csv
```

200 distinct captions from graph and dev (150 with marker-like wording, 50 others). Reports
precision, recall and F1 for marker plus polarity, with a bootstrap 95% CI (target F1 ≥ 0.90).

## Step 6: embeddings

```bash
python3.10 scripts/06_encode.py --selection-dir data/interim/01_pathology \
    --text-dir data/interim/04_text --split-dir data/interim/02_split \
    --multicare-dir data/raw/multicare --out-dir data/interim/06_encode --device cuda:0
```

- **Images**, all splits (test images are needed as queries later; an image does not reveal the
  diagnosis in words), with an image-text model: `--image-model quiltnet` (default,
  wisdomik/QuiltNet-B-32, open weights), `plip`, `biomedclip`, or `conch` once you have access.
- **Captions** of graph-split images, with the same model's text encoder, so images and captions
  share one space. Identical captions (panels of one figure) are encoded once.
- **Case-text chunks** of graph-split cases with MedCPT's article encoder, each as
  [article title, chunk text], up to 512 tokens.
- Dev and test captions and text are **not** encoded here: they are queries, and are encoded only
  after the diagnosis is masked.
- All vectors are L2-normalised float16 (cosine = dot product), row-aligned with a parquet table:
  `images_<model>`, `captions_<model>`, `chunks_medcpt` (.npy + .parquet). Unreadable images get a
  zero vector and `ok = False`.
- `encode_report.md` checks the embeddings: image-to-own-caption retrieval among 1,000 graph
  images (recall@1/5/10 against chance), stain agreement of each micrograph's 10 nearest images
  from other cases, and near-duplicates of dev/test images among graph images (a second leakage
  check after the split's BiomedCLIP and pixel-hash grouping).
- GPU memory: QuiltNet (ViT-B/32) and MedCPT (BERT-base) need a few GB each and fit beside a running
  vLLM server. Lower `--batch-size` / `--text-batch-size` on out-of-memory errors.

**CONCH** (MahmoodLab/CONCH, the model the design names) is gated. Request access on its Hugging
Face page (institutional e-mail), create a read token, then:

```bash
huggingface-cli login            # or: export HF_TOKEN=hf_...
pip install --user git+https://github.com/Mahmoodlab/CONCH.git
python3.10 scripts/06_encode.py ... --image-model conch --skip chunks
```

The CONCH branch of `pathographrag/encoders.py` follows the package's documented API but has not
been run here (no access); QuiltNet, PLIP, BiomedCLIP and MedCPT use the standard open_clip and
transformers loaders. The tests run the whole step with numpy stand-in encoders (`toy`).

## Step 7: case graph

```bash
python3.10 scripts/07_build_graph.py --selection-dir data/interim/01_pathology \
    --text-dir data/interim/04_text --split-dir data/interim/02_split \
    --extract-dir data/interim/05_extract --encode-dir data/interim/06_encode \
    --alt-encode quiltnet=data/interim/06_encode_quiltnet \
    --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
    --out-dir data/interim/07_graph
```

Builds the graph from the **graph split only** (dev and test never enter it) as node and edge tables,
`nodes/<Label>.parquet` and `edges/<TYPE>.parquet`, the canonical form that step 8 loads.

| Node | Key | From |
| --- | --- | --- |
| Article | PMCID | step 1 (title, year, journal, licence, PubMed MeSH terms) |
| Case | case ID | steps 1 and 5 (age, sex, final diagnosis, basis, `pathology_based`, `veterinary`) |
| Image | file name | steps 1, 5, 6 (caption, stain, kind, magnification, embedding rows) |
| Chunk | chunk ID | steps 4, 6 (text, order, `has_diagnosis`, embedding row) |
| Stain | MultiCaRe class or special stain | taxonomy + caption extraction (PAS, GMS, reticulin ...) |
| Marker | canonical name | step 5 |
| Finding | normalised phrase | step 5 (caption and case-text findings) |
| Diagnosis | MeSH UI (or `TXT:` + text when not linked) | step 5 + MeSH |
| Organ | MeSH UI | case primary site + MeSH anatomy |

Edges: DESCRIBES, HAS_IMAGE, HAS_CHUNK, REFERENCED_IN (image to the chunk that cites it),
STAINED_WITH, POSITIVE_FOR / NEGATIVE_FOR / EQUIVOCAL_FOR / TESTED_FOR (from an Image when the caption
states the result, from a Case when the case text does; extent, percent, quote, confidence), SHOWS,
HAS_FINDING, DIAGNOSED_WITH (final or differential, with link method and score), LOCATED_IN, IS_A
(stain taxonomy; MeSH tree for diagnoses and organs, up to the roots) and MARKER_PROFILE (for each
diagnosis, how many graph cases were positive or negative for each marker).
`case_marker_summary.parquet` holds one consolidated result per case and marker (positive, negative,
conflicting, equivocal, tested) for retrieval.

**MeSH linking** (`pathographrag/mesh.py`, no scispaCy needed): diseases are descriptors under C and
F03 plus rare-disease supplementary records (class 3, placed in the tree through their mapped
headings); sites use anatomy A01-A10 and A13-A17. A string links by exact term (inverted MeSH forms
included), the same words in another order, character-trigram TF-IDF (cosine >= 0.85, compared only
with terms sharing the head word, trigrams MeSH never uses counted against the score, and rejected
when the MeSH term adds a distinctive word the text lacks: "phyllodes tumor" never becomes "phyllodes
tumor of the prostate", "noncalcifying" never "calcifying"), or, failing those, after dropping leading
modifiers one at a time (a more general concept, `general`: "malignant glomus tumor" -> Glomus Tumor).
A `general` link never lands on a top-level category (tree depth 1: Neoplasms, Infections ...), which
would put unrelated cases under one node; such diagnoses stay text. A MeSH term with a number the text
lacks is a different concept ("chromosome 9" is not "chromosome 16"). A diagnosis is linked whole
first ("granulomatosis with polyangiitis") and split into parts only when the whole does not link
(also after spelling out abbreviations: "GIST and HCC"); qualifier-only parts ("NOS", "WHO grade I")
are skipped. Abbreviations are expanded first from the case text's own definitions, then from a list
of common ones (GIST, DLBCL, RCC, LCH, STS, AITL ...). Site phrases map adjectives to organs (pulmonary
-> lung) and phrases such as "upper lobe" (lung), "left atrium" (heart atria), "small bowel",
"pituitary", "posterior fossa", "inguinal" (groin), "gluteal" (buttocks), "leptomeninges",
"intracranial" (brain), "temporal region" (temporal lobe), and drop position words. The report lists
unlinked diagnoses and samples of fuzzy and general links to check.

**Checks** in `graph_report.md`: every image has a case and (excluding gross specimens) a stain,
target 95%; embeddings present; images both positive and negative for one marker (usually two cell
populations in one caption); cases with conflicting results (biopsy vs resection); no dev/test item;
veterinary cases kept but flagged; and the marker profiles of the 10 most frequent diagnoses as a
sanity check.

## Step 8: Neo4j

Neo4j 5.26 LTS (Java 17 or 21) runs from the tarball as your own user, no root or Docker needed:

```bash
cd /data/praj && wget https://dist.neo4j.org/neo4j-community-5.26.33-unix.tar.gz
tar xzf neo4j-community-5.26.33-unix.tar.gz && mv neo4j-community-5.26.33 neo4j
# in neo4j/conf/neo4j.conf: server.bolt.listen_address=127.0.0.1:17687,
#   server.http.listen_address=127.0.0.1:17474, heap and page cache 8g
# Set the initial password only for a new data directory, before the first start.
neo4j/bin/neo4j-admin dbms set-initial-password "$NEO4J_PASSWORD" && neo4j/bin/neo4j start
```

Then:

```bash
read -rsp "Neo4j password: " NEO4J_PASSWORD && export NEO4J_PASSWORD && echo
python3.10 scripts/08_load_neo4j.py --graph-dir data/interim/07_graph --dry-run
# For a new, empty isolated database:
python3.10 scripts/08_load_neo4j.py --graph-dir data/interim/07_graph \
  --uri bolt://127.0.0.1:17687 --database neo4j --no-reset
```

The loader accepts `NEO4J_PASSWORD` or a private `--password-file` (file permissions `600` or stricter).
It does not prompt, to avoid exposing a password in a non-interactive run. Never put the password
directly in a command argument.

`--no-reset` checks that the target database is empty before writing. To rebuild an existing database,
use `--allow-reset` only after confirming that its contents may be deleted. The loader requires an
explicit database and one of these two modes; it will not silently reset or append to unknown data.
The loader creates a uniqueness
constraint per node key, stores vectors with `db.create.setNodeVectorProperty` (float32), and creates
cosine vector indexes `image_embedding` (CONCH), `image_caption_embedding` (CONCH text encoder, same
space), `image_embedding_quiltnet` and `chunk_embedding` (MedCPT), plus full-text indexes
`image_caption` and `chunk_text`. `load_report.md` compares node and edge counts in Neo4j with the
tables, checks the structure rules, runs a signed-marker pattern query ("CD34 positive and S100
negative") against the same count from the tables, and checks that the vector index returns the same
neighbours as exact search.

Example queries:

```cypher
// cases with CD34-positive, S100-negative results, from an image caption or the case text
MATCH (c:Case)
WHERE (EXISTS { (c)-[:POSITIVE_FOR]->(:Marker {marker: 'CD34'}) } OR EXISTS { (c)-[:HAS_IMAGE]->(:Image)-[:POSITIVE_FOR]->(:Marker {marker: 'CD34'}) })
  AND (EXISTS { (c)-[:NEGATIVE_FOR]->(:Marker {marker: 'S100'}) } OR EXISTS { (c)-[:HAS_IMAGE]->(:Image)-[:NEGATIVE_FOR]->(:Marker {marker: 'S100'}) })
RETURN c.case_id, c.final_diagnosis LIMIT 20;

// the 10 images closest to a given image
MATCH (i:Image {file: $file})
CALL db.index.vector.queryNodes('image_embedding', 10, i.embedding) YIELD node, score
RETURN node.file, node.stain_primary, score;
```

## Step 9: benchmark

Turns every benchmark-eligible dev and test case (a stated final diagnosis, named in the text, human
patient) into a test question: the case text and its pathology images with the diagnosis taken out.
Needs the vLLM server (step 5) for the leak check:

```bash
python3.10 scripts/09_build_benchmark.py --selection-dir data/interim/01_pathology \
    --text-dir data/interim/04_text --split-dir data/interim/02_split \
    --extract-dir data/interim/05_extract --encode-dir data/interim/06_encode \
    --alt-encode quiltnet=data/interim/06_encode_quiltnet --multicare-dir data/raw/multicare \
    --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
    --mesh-cache data/interim/07_graph/mesh_cache --out-dir data/interim/09_benchmark
```

What happens to each case (`pathographrag/benchmark.py`):

1. **Duplicates and animals.** A dev/test image whose nearest graph image (CONCH or QuiltNet, cosine
   >= 0.95) is also a pixel near-duplicate (difference hash, Hamming <= 10; flat pictures skipped)
   drops its case: image retrieval would find the published answer. Veterinary cases that step 5
   missed ("three one-month-old donkey foals") are dropped too.
2. **Gold check.** The model reads the whole case, the article's title and keywords, and the recorded
   final diagnosis, and says whether it is the conclusion the authors reached (the resection, not an
   earlier biopsy; not a mimic the case was compared with; abbreviations written out only as the text,
   title or keywords define them: "HSE" is herpes simplex esophagitis in one report, encephalitis in
   another; "KFD" is Kikuchi-Fujimoto disease). A correction or an expansion of a bare abbreviation
   ("ED" -> elastofibroma dorsi) is used only if its words are in the sentence cited, its neighbours or
   the title and keywords; everything below (masking, MeSH, the review) uses the checked diagnosis.
   Added detail (grade, stage, site, cause, "massive necrotic") is not a correction: the recorded
   diagnosis is kept, and the model's wording is stored as `gold_check_text`. An expansion that does
   not fit its abbreviation ("Leydig cell endocervical hyperplasia (LEGH)") is flagged as
   `expansion_suspect`, and a diagnosis naming no disease ("chronic inflammatory process") drops the
   case. The title is used only here and to learn abbreviations; the question never shows it.
3. **Masking.** Abbreviations are learnt from the text, the captions and the title. In every
   sentence and caption, the words naming the diagnosis are replaced by
   `[diagnosis withheld]` and the rest stays as evidence ("CD117 and DOG1 positive, consistent with
   [diagnosis withheld]"); if the sentence still names it (the words are apart: "adenocarcinoma,
   likely of pulmonary origin"), those words are masked one by one, and only a sentence still naming
   it after that is hidden. An organ and its adjective are the same word ("pulmonary adenocarcinoma"
   for lung adenocarcinoma), stage words do not count ("metastatic", "recurrent", "classic"), an
   organism in the diagnosis is masked in full or abbreviated ("Strongyloides stercoralis",
   "S. stercoralis"), and so is the organism behind a common infectious diagnosis ("Echinococcus
   granulosus" for hydatid cyst, "MTBC" for tuberculosis; `_ORGANISMS` in diagnosis.py), a second
   disease joined by "combined with", "coexisting" or "concomitant" is masked too, "antituberculosis"
   counts as naming tuberculosis, and an abbreviation used as a measured marker ("SCC antigen 2.2
   ng/mL") is left alone. Tumour and neoplasm are the same word, a cancer is named by its histological
   type ("adenocarcinoma of the sigmoid colon" for sigmoid colon cancer), a grade beside a broad head
   does not count ("adenocarcinoma" names poorly differentiated adenocarcinoma), common species of an
   infection's organism are known ("T. gondii", "E. granulosus"), and cell descriptions stay ("atypical
   large lymphocytes"). A run of diagnosis
   words, the case's abbreviations and glue words ("cell", "of", "tumour"), allowing one inserted word
   ("solitary anaplastic fibrous tumour"), is replaced only when it holds an abbreviation or enough of
   one part's distinctive words (the sentence rule), so "fibrous stroma", "Langerhans cells and
   histiocytes" or "multinucleated giant cells" (in a giant cell tumour) stay as evidence. A site
   adjective matching the case's site is not a distinctive word ("lipoma" names gastric lipoma).
4. **Leak check.** The model reads the masked case with the withheld diagnosis and names the words
   that still give it away, with the sentence [S..] or caption [C..] they are in. Knowing the answer,
   it also reads it into typical findings, so each claim is first screened: the words must be in the
   case (any case, spacing, hyphenation, singular or plural), and claims of only the placeholder,
   generic words or marker results ("SMARCB1-deficient") are rejected; the case's own abbreviations
   are accepted. The rest are judged on their own, without the case: same disease (also without site
   or grade, or the organism of an infection), synonym, abbreviation or more specific form (masked),
   or broader category, different disease or finding (rejected). Accepted words are masked wherever
   they occur (an organism also as genus and abbreviated name: "Penicillium", "P. rubens"), and the
   case is checked again; a case still naming new words after three rounds is dropped. Answers and
   judgements are cached by prompt, so a rerun is free and a changed mask is checked again.
5. **Gold.** The checked diagnosis linked to MeSH with the step 7 linker, with all ancestors, the
   recorded one beside it, the differentials, the case's consolidated markers, the diagnosis basis,
   the `pathology_based` subgroup flag and `marker_named` (a diagnosis carrying a marker's name,
   "IgG4-related disease", whose key evidence cannot be shown without naming it).

Outputs: `benchmark_test.jsonl` and `benchmark_dev.jsonl` (one question per line: `query` with the
visible sentences, images with masked captions, embedding rows and the markers in what is visible;
`gold`; `masking` with what was hidden, masked and why), `exclusions.csv`, `duplicate_images.csv`,
`leak_terms.csv`, `leak_rejected.csv`, `benchmark_report.md`, and `review_test.csv` (UTF-8, opens in
Excel): 50 random test questions with the full masked text, the original wording of every changed
sentence and the masked words, to mark `gold_mesh_ok`, `still_reveals` and `hid_evidence` (yes/no).
`--review-exclude reviewed.csv` draws questions not reviewed before. `visible_markers` come from the
step 5 extraction of the unmasked case (restricted to visible sentences and captions); the main system
re-extracts from the masked query, and the stored markers serve the oracle-query ablation.

### Audit and known limitations

Seven rounds of 50 test questions each were reviewed by hand; rounds 1-6 shaped the rules (development)
and round 7, on 50 questions not seen before, is the audit of the frozen benchmark (built with
Qwen2.5-72B-Instruct-AWQ for the gold check, leak check and judge): the question still names the
diagnosis in part in 10/50 (20%, 95% CI 11-33%), evidence was lost in 5/50 (10%, 4-21%; two of these
were masking bugs fixed afterwards, which only restore text that does not name the diagnosis: an
abbreviation claim now masks its capitals only, so the unit "mm" is not taken for "MM", and AL
amyloidosis no longer masks the "AA" stain), no gold diagnosis was wrong (0/50, 0-7%), and the MeSH
link was right in 42/45 linked questions.

What still leaks, for a later version: one part of a combined diagnosis ("X complicated by Y"); a more
specific form named only in a sibling term ("EBV-negative DLBCL" for PTLD, "diffuse large B-cell
lymphoma" for PMBCL); synonyms the checker misses ("myxoid" for mucinous sarcoma, "warts" for
condyloma); an organism or treatment behind an abbreviated diagnosis ("anti-TB therapy" for MTL,
"B. henselae" for CSD); a subtype given in parentheses ("uterine corpus cancer (mesonephric-like
adenocarcinoma)"); and gene-named abbreviations ("NF1"). Diagnoses named after a marker (IgG4, C3,
anti-NXP-2, gene fusions) cannot be masked without losing their key evidence; they are flagged
`marker_named` for a separate analysis.

## Step 10: retrieval

Finds, for every benchmark question, the most similar graph cases (the knowledge base: graph-split
cases with a final diagnosis, human patients). Two scripts:

```bash
# 10a: read the masked questions like the graph cases (vLLM server; the text encoder on a free GPU)
python3.10 scripts/10a_prepare_queries.py --benchmark-dir data/benchmark_v1 \
    --out-dir data/interim/10_queries --device cuda:0

# 10b: retrieve and score (CPU, no LLM); tune on dev, run test once at the end
python3.10 scripts/10b_retrieve.py --benchmark-dir data/benchmark_v1 \
    --queries-dir data/interim/10_queries --graph-dir data/interim/07_graph \
    --encode-dir data/interim/06_encode \
    --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
    --mesh-cache data/interim/07_graph/mesh_cache --out-dir data/interim/10_retrieval --splits dev
```

**10a** runs the step 5 case and caption prompts, unchanged, on the visible masked sentences and the
masked captions (withheld captions skipped), with the step 5 post-processing, so a question's markers,
findings and site come out in the graph's vocabulary; only the masked question is read. The model is
also asked for a final diagnosis (the prompt is the same); the answer is never used, and how often it
names one from the masked text is reported as a leak signal. The visible sentences are chunked as in
step 4 (placeholders removed) and encoded with MedCPT without a title. The report compares the
markers with those step 9 stored from the unmasked case.

**10b** (`pathographrag/retrieval.py`) ranks the knowledge base four ways:

- **graph**: each positive or negative marker result of the question adds its weight to the cases with
  the same result and subtracts it from those with the opposite one (weights: inverse document
  frequency of the result in the knowledge base); the same finding (`finding_key`) and the same organ
  (MeSH; a parent or child organ at half weight) add theirs. Ties go to the closer marker profile.
- **image**: CONCH cosine with knowledge-base images of the same kind and stain (unknown stains are
  compared with all); a case scores its best pair.
- **bm25**: BM25 over each case's text and captions, the question's sentences and captions as the query.
- **dense**: MedCPT; for each question chunk the best chunk of a case, averaged over question chunks.

Each gives its top 100; reciprocal-rank fusion (k = 60) joins them; a case whose marker results
contradict the question more often than they agree has its score halved; and at most two cases per
diagnosis stay in the first ten, so the evidence covers several candidate diagnoses (`--weights`,
`--rrf-k`, `--demote`, `--cap`).

Scoring needs no LLM. A retrieved case is a **hit** ("same") when a pathologist would accept its final
diagnosis as the answer to the question: the same specific MeSH concept for the main diagnosis; every
content word of the gold, and its head when that is a generic word (a neuroendocrine tumour is not a
neuroendocrine carcinoma); a concept below the gold's (T-cell lymphoma for NHL); or the same concept at
another site or extent (DLBCL of the stomach and of the anal canal), except a carcinoma of another organ.
Never when the two state different values of a qualifier (well-differentiated vs dedifferentiated
liposarcoma; low vs high grade; benign, borderline or malignant; in situ vs invasive; acute vs chronic),
and never through a secondary part ("small cell carcinoma with a urothelial carcinoma component" for
urothelial carcinoma). **Related**: those two exceptions, a broader name, one or two IS_A steps apart or
siblings under a parent at depth 3 or more (never through umbrella concepts such as Carcinoma or
Neoplasms, Glandular and Epithelial), or a disease stem of seven letters (leiomyomatosis,
leiomyosarcoma). The rules came from a blind review of 60 retrieved pairs (round 1: 73% agreement,
kappa 0.60, with the first version); **10d** (`scripts/10d_check_scorer.py`) scores filled sheets again
with the current rules and reports the 3 x 3 table, kappa, and the same-vs-not and related-vs-other
agreement with Wilson intervals, and every disagreement with its rule. A fresh sheet (step 10b with
`--review-exclude` for the questions seen before) is the audit.

**Scorer audit (round 2, frozen rules, 60 pairs from questions not reviewed before):** same vs not
54/60 (90%, 95% CI 80-95%; the scorer's "same" was the person's in 17 of 20, and found 17 of the
person's 20), related or same vs other 52/60 (87%, 76-93%), all three levels 48/60 (80%, kappa 0.70,
linearly weighted 0.74). The weakest rules: `more_specific_mesh` (2 of 6 right over both rounds: MeSH puts
lipoblastoma under lipoma and alveolar soft part sarcoma under sarcoma) and `mesh_sibling` for related (5
of 9 in round 2); several disagreements are borderline calls the reviewer marked as such. The rules are
frozen at this version for every result reported. The report gives hit@1/5/10, MRR@10, related hit@10 and
recall@100 for every retriever, the fusion steps and "graph (stored markers)", which uses the markers
step 9 stored from the unmasked extraction (the ceiling for the extraction step); the final list by
subgroup (pathology-based, marker-named, with or without images, gold in the knowledge base or not,
with Wilson intervals); fusion without each retriever; the share of questions whose gold diagnosis
exists in the knowledge base at all (a hit is impossible otherwise); and worked examples.

Outputs: `fused_<split>.parquet` (the final list with each retriever's rank, marker agreements and
contradictions: the input of the answer step), `runs_<split>.parquet` (every list, for re-fusing
offline), `eval_<split>.parquet` (first-hit ranks per question), `leak_signal_<split>.csv`,
`review_matcher_<split>.csv` with its `_key` file, `retrieval_report.md`.

Two more things in the report. **Leak signal:** the step 5 prompt asks for a final diagnosis, and on
the masked question the extractor sometimes still names one; when it names the gold, the question is
reported as a separate subgroup (a sensitivity analysis), and `leak_signal_<split>.csv` says for each
such case whether all the named words are visible (a residual leak) or not (an inference from the
evidence). **Scorer check:** `review_matcher_<split>.csv` is a blind sheet of 60 retrieved pairs (20 per
automatic level, shuffled): mark `human` as same (the gold disease, or a more specific form of it),
related (a broader category or a close relative a pathologist would weigh in the same differential)
or other; the automatic levels and the rule behind each are in `review_matcher_<split>_key.csv`.

**10c** (`scripts/10c_tune_fusion.py --retrieval-dir data/interim/10_retrieval --split dev`) re-fuses the
stored lists for every combination of weights (0, 0.5, 1, 1.5, 2 for graph, image, bm25 and one of the
two dense lists) and RRF k (10, 30, 60, 100), in about a minute. Picking the best of thousands of
combinations on the same questions flatters it, so the gain over the default is estimated by 5-fold
cross-validation (chosen on four parts, scored on the fifth); the combination chosen on all of dev and
the matching step 10b options are printed, to be used only if the cross-validated gain is clearly
positive.

## Step 11: answers

The model answers each question with a diagnosis, up to three alternatives, a confidence and the
evidence for it, each point quoted from a numbered source: the question's sentences [S#] and captions
[C#] and, when given, the past cases [E#] (`pathographrag/answer.py`). Needs the vLLM server:

```bash
python3.10 scripts/11_answer.py --benchmark-dir data/benchmark_v1 \
    --retrieval-dir data/interim/10_retrieval --queries-dir data/interim/10_queries \
    --graph-dir data/interim/07_graph \
    --mesh-desc data/raw/mesh/desc2026.gz --mesh-supp data/raw/mesh/supp2026.gz \
    --mesh-cache data/interim/07_graph/mesh_cache \
    --out-dir data/interim/11_answers --split dev --limit 100     # pilot; then without --limit
```

Three conditions, same model, prompt and settings, only the evidence differs: **none** (the question
alone: what the model knows by itself), **bm25** (the top 10 past cases from BM25 over text: a
conventional text RAG) and **fused** (the top 10 from step 10b's fused graph, image, BM25 and dense
retrieval: PathoGraphRAG). Each past case is shown with its diagnosis, site, age and sex, marker results
(those the question also reports first), microscopic findings and the excerpt of its text sharing most
words with the question. The prompt says the past cases are look-alikes whose diagnosis may not be
this patient's. With `--evidence-format structured` (the default) each past case also lists its marker
results as in this patient and opposite to this patient (the graph's marker edges against the markers
step 10a read from the question), and a line groups the past cases by diagnosis ("solitary fibrous
tumour (E1, E4); hemangiopericytoma (E2)"); `plain` leaves both out (the first pilot's format, kept for
the ablation). The system prompt is the same in every condition and format. The question's images are not shown to the language model (it reads text); they act
through the image retriever.

Scoring: the answer is linked to MeSH with the step 7 linker and compared with the gold by the step 10
DiagnosisMatcher (correct = same). A rule-based verifier checks every quoted point: its source must be in
the prompt and the quote must be found there. The report gives accuracy with Wilson intervals, top-3
accuracy, paired exact McNemar tests between conditions, subgroups (pathology-based, marker-named, gold
in the knowledge base or not, no leak signal), how the retrieval answers use the past cases (gold shown
and used or not; answers that follow a past case, right or misled; questions gained and lost against
the question alone) and the citation check. Answers are cached by question, condition and prompt; a
rerun with fewer conditions writes a report for those only.

**Second opinion** (`--conditions none,bm25,fused,bm25_revise,fused_revise`): the model first answers
from the question alone (the `none` answer, reused), then sees the past cases with that first reading
and is told to keep it unless this patient's own findings, checked against the past cases, clearly point
elsewhere. It answers the failure the first dev runs showed: answers that follow a look-alike's diagnosis
(70-75% of retrieval answers) lose questions the model had right by itself. The report says how often
the second opinion kept the first reading and, when it changed, whether wrong became right or right
became wrong.

`review_answers_<split>.csv` is a blind sheet of 60 answers (20 per automatic level, one per question,
conditions mixed and not shown) to mark same / related / other against the gold, with the same rules as
the retrieval sheet; the condition and the automatic level are in the `_key` file, and step 10d checks a
filled sheet (`--review review_answers_dev.csv --key review_answers_dev_key.csv`, with the MeSH options:
answers are linked again).

**Answer-scoring audit (60 answers, dev, conditions mixed and hidden):** the rules are strict on
answers. When they say same the person agreed 19 of 20 times, but they found only 19 of the 29 answers
the person accepted (same vs not 49/60, 82%, 95% CI 70-89%; kappa on three grades 0.45). The misses are
wording the rules cannot see: an organ noun for its adjective ("prostate" for prostatic), a sub-site
("lesser curvature of the gastric body"), an organism for its disease ("Aspergillus infection"), synonyms
("cyst of the canal of Nuck" for its hydrocele), and the right disease with its subtype or site left out
("lichen planus" for actinic oral lichen planus). Rule-scored accuracy is therefore a lower bound; step 12
adds a judge.

## Step 12: LLM judge

`scripts/12_judge.py` (`pathographrag/judge.py`) has a language model grade each answer against the gold
with the reviewer's rubric, seeing what the reviewer saw (the two diagnoses and their MeSH headings, not
the case); the rubric's examples are not pairs from the reviewed sheets. Best run with a larger model
than the one that answered (Qwen2.5-72B-Instruct-AWQ for the 14B's answers). It reports three scorers:
the rules, the judge, and both (the higher grade of the two), first against every filled sheet (180
pairs: the two retrieval rounds and the answer sheet; agreement on same vs not with precision and
recall, related or same vs other, kappa), then per answers file and condition with Wilson intervals and
paired McNemar tests, beside the rule accuracy corrected by the answer sheet (the share the person
called same at each automatic grade, applied to all answers). With `--selection-dir` it also gives
accuracy by publication year (quartiles): the question alone doing much better on older articles than on
recent ones would point to answers remembered from training, which the time-based test split is there to
avoid. Identical pairs are judged once; answers are cached.

**Dev results (694 questions; correct = rules + judge, which agreed with the person on 88% of answers,
kappa 0.70):** with Qwen2.5-14B, question only 44.8%, text RAG 47.7%, PathoGraphRAG 50.6% (+5.8 points
over the question alone, p = 0.003; the judge alone: +7.1, p < 0.001, and +4.2 over text RAG, p = 0.015).
With Qwen2.5-72B-AWQ the question alone is already at 58.4% and neither retrieval condition helps
(PathoGraphRAG 55.8%, -2.6 points, p = 0.22): the larger model loses about as many questions by following
a past case as it gains from them. The judge alone agreed with the person on same vs not in 87% of all
180 pairs (precision 56/64, recall 56/71).

**Checking the scorers on test.** `tools/answer_review_sheet.py build` draws a blind Excel sheet from the
two models' step 11 test answers (`--answers label=answers_test.parquet --benchmark-dir`, or from step 11
review sheets with `--sheet`; 10 answers per model and automatic grade, one per question; the model,
condition and rules' grade go to a separate `_key` file), with a drop-down for `human` and the rubric on an
Instructions tab. `collect` turns the filled workbook back into the CSV that `--validate` reads; with the
test answers and the test judge's cache (`--out-dir data/interim/12_judge_test`) every pair is already
judged, so no vLLM server is needed.

**Test audit (independent physician, MD general medicine; 60 answers, 30 per model, blind):** rules + judge
agreed on same vs not for 91.7% (95% CI 82-96, kappa 0.68), the judge alone 90.0%, the rules alone 78.3%
(precision 18/20). The judge's errors ran both ways (3 and 3), and it agreed as well on its own (72B) answers
(93%) as on the 14B's (87%).

## Step 13: a textbook-knowledge baseline

`scripts/13_knowledge.py` gives every question passages from medical textbooks instead of past cases: the
MedRAG Textbooks corpus (Xiong et al., Findings of ACL 2024; 18 textbooks, Robbins and Pathoma among them,
125,847 snippets of at most 1,000 characters), searched the way step 10 searches cases (BM25 over the
visible question, MedCPT with step 10a's question chunks averaged, reciprocal-rank fusion k = 60), with
nothing tuned. Step 11's `know` and `know_revise` conditions show the first 10 passages directly or as a
second opinion; the system prompt and evidence header name passages instead of past cases, and every case
condition's prompt is unchanged (a test pins them), so cached answers stand. Added after the test run, as
a comparison asked for by the literature: do past cases help more than textbook knowledge?

```bash
python3.10 -c "from huggingface_hub import snapshot_download; snapshot_download('MedRAG/textbooks', repo_type='dataset', local_dir='data/raw/medrag_textbooks')"
python3.10 scripts/13_knowledge.py --corpus-dir data/raw/medrag_textbooks/chunk \
    --benchmark-dir data/benchmark_v1 --queries-dir data/interim/10_queries \
    --out-dir data/interim/13_knowledge --splits dev,test --device cuda:0
# then step 11 with all seven conditions (the five case conditions come from the cache):
#   --conditions none,bm25,fused,bm25_revise,fused_revise,know,know_revise --knowledge-dir data/interim/13_knowledge
```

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
longest match, negation, whole-token matching). The image-check tests run the real open_clip
code with a randomly initialised model on CPU (skipped when open_clip is not installed). They
pass on Python 3.10, 3.11 and 3.13 with pandas 1.5, 2.0 and 3.0 (earlier versions also with 2.2 and 2.3, and torch 2.3.1).
The extraction tests run against a local fake vLLM server that can reject schema modes,
enforce a context window and cut answers off at the token limit.

## Tools

`tools/dump_taxonomy.py` prints any branch of the MCR_TX taxonomy from the OWL file shipped in
multiversity:

```bash
python tools/dump_taxonomy.py <site-packages>/multiversity/data/GT_MCR_TX_input_format.owx pathology
```

`tools/audit_tiers.py` breaks down the fidelity check's mismatches, lists the caption phrases
that put images into tier B, and writes a review sheet (HTML with embedded images, plus a CSV
to fill in) with a random sample from each tier.

`tools/build_caption_resources.py` regenerates `pathographrag/resources/` (the annotated
n-grams and the label-to-image-type map) from an installed multiversity package. multiversity
is CC0 1.0, so these files are vendored here.
