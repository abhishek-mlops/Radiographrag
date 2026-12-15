# RadiographRAG

A research prototype for retrieving similar published radiology cases while preserving
source-linked evidence from the radiology case and its related departments. Pathology,
laboratory, surgery, and clinical evidence remain available as supporting evidence; the
separate pathology-selection pipeline is not part of this project.

## Setup

Use Python 3.10 or newer:

```bash
pip install -r requirements.txt
```

For GPU image and text encoders, install the packages in `requirements-gpu.txt` in an
environment compatible with the server's CUDA and PyTorch versions.

## Radiology pipeline

Download the MultiCaRe release with all image modalities so same-case ancillary evidence
is retained:

```bash
python scripts/00_download_multicare.py \
    --dest data/raw/multicare --images all --record-id 20416562

python scripts/01_select_radiology.py \
    --multicare-dir data/raw/multicare --out-dir data/interim/01_radiology

python scripts/02_split.py --domain radiology \
    --selection-dir data/interim/01_radiology \
    --multicare-dir data/raw/multicare --test-from-year 2025 \
    --out-dir data/interim/02_radiology_split

python scripts/04_prepare_text.py --domain radiology \
    --selection-dir data/interim/01_radiology \
    --split-dir data/interim/02_radiology_split \
    --out-dir data/interim/04_radiology_text

python scripts/05_extract_radiology.py \
    --text-dir data/interim/04_radiology_text \
    --split-dir data/interim/02_radiology_split \
    --out-dir data/interim/05_radiology_extract
```

Start with a small extraction sample and have a clinician review the facts and source quotes
before scaling up. Quote matching verifies provenance, not clinical correctness.

Embedding, graph construction, and hybrid retrieval prototypes are available in
`scripts/06_encode.py`, `scripts/07_build_radiology_graph.py`, and
`pathographrag/radiology_retrieval.py`. Retrieval quality has not been validated as a
clinical tool. Keep the held-out test split untouched during tuning.

## Data and generated files

Raw MultiCaRe data, downloaded images, embeddings, intermediate tables, logs, and clinician
review files are excluded from Git. Follow the MultiCaRe release terms when downloading or
using the dataset. This project is for research, not clinical use.
