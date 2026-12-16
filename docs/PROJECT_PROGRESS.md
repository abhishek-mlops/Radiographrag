# RadiographRAG Project Progress

A research prototype for retrieving similar published radiology cases while preserving source-linked evidence from radiology cases and related departments (pathology, laboratory, surgery, clinical).

## Project Phases

| Phase | Step | Status | Evidence |
|-------|------|--------|----------|
| **1** | Dataset Preparation | ✅ COMPLETE | 22,496 cases selected, split into Library (18K), Dev (2K), Test (2.5K) |
| **2** | Initial Medical Review | ✅ COMPLETE | Clinician review of 100-case pilot reviewed and approved |
| **3** | Structured Fact Extraction | ✅ COMPLETE | 1,023 evidence-verified facts extracted from 100-case pilot |
| **4** | MeSH Normalization | ✅ COMPLETE | Medical terminology standardization applied |
| **5** | Text & Image Embeddings | ✅ COMPLETE | BiomedCLIP (512-dim) for images, MedCPT (768-dim) for text |
| **6** | Knowledge Graph Construction | ✅ COMPLETE | 16,840 articles, 55,432 images, 269 facts with embeddings |
| **7** | Benchmark & Masking | ✅ IN PROGRESS | Benchmarks run, retrieval experiments in progress |
| **8** | Hybrid Retrieval & Ranking | ⏳ NOT STARTED | Pipeline scripts ready |
| **9** | Answer Generation | ⏳ NOT STARTED | Not yet implemented |
| **10** | Scoring & Doctor Validation | ⏳ NOT STARTED | Pending |
| **11** | Statistical Comparison | ⏳ NOT STARTED | Pending |
| **12** | Final Clinical Review & Conclusions | ⏳ NOT STARTED | Awaiting final validation |

## Current Position: ~55% Complete

### What is Ready:
- ✅ Phase 1 & 2 completed (data prep, embeddings, graph)
- ✅ Initial extraction done (100-case pilot with clinical review)
- ✅ Pipeline scripts 00-08 are ready to run

## Data Directory Structure

```
data/
├── raw/                   # MultiCaRe dataset (excluded from git)
├── interim/
│   ├── 01_radiology/     # Selected radiology cases
│   ├── 02_radiology_split/  # Train/dev/test splits
│   ├── 04_radiology_text/   # Prepared text data
│   ├── 05_radiology_extract_pilot/  # 100-case extraction
│   ├── 06_radiology_encode/         # Embeddings
│   └── 07_radiology_graph_pilot/    # Knowledge graph
└── benchmark_v1/           # Benchmark data
```

## Running the Pipeline

### Full Pipeline (recommended starting point)
```bash
# Step 0: Download MultiCaRe
python scripts/00_download_multicare.py --dest data/raw/multicare --images all

# Step 1: Select radiology cases
python scripts/01_select_radiology.py --multicare-dir data/raw/multicare --out-dir data/interim/01_radiology

# Step 2: Split dataset
python scripts/02_split.py --domain radiology --split-dir data/interim/02_radiology_split

# Step 4: Prepare text
python scripts/04_prepare_text.py --domain radiology --text-dir data/interim/04_radiology_text

# Step 5: Extract findings
python scripts/05_extract_radiology.py --text-dir data/interim/04_radiology_text --out-dir data/interim/05_radiology_extract

# Step 6: Generate embeddings
python scripts/06_encode.py --domain radiology --encode-dir data/interim/06_radiology_encode

# Step 7: Build knowledge graph
python scripts/07_build_radiology_graph.py --graph-dir data/interim/07_radiology_graph
```

### Quick Retrieval Test
```python
from pathographrag.graph import read_graph
from pathographrag.radiology_retrieval import RadiologyRetriever
import numpy as np

# Load graph and embeddings
graph = read_graph('data/interim/07_radiology_graph_pilot')
image_emb = np.load('data/interim/06_radiology_encode/images_biomedclip.npy')
chunk_emb = np.load('data/interim/06_radiology_encode/chunks_medcpt.npy')

# Create retriever
retriever = RadiologyRetriever(graph, image_embeddings=image_emb, chunk_embeddings=chunk_emb)

# Run search
results = retriever.search({'text': 'lung nodule mass lesion'}, top_n=5)
for r in results:
    print(f"{r['case_id']}: {r['final_diagnosis']}")
```

## Key Files

- `scripts/00-08_*.py` - Pipeline scripts
- `pathographrag/radiology_retrieval.py` - Hybrid retrieval system
- `pathographrag/llm.py` - LLM client for extraction
- `pathographrag/encoders.py` - Image and text embedding models

## Note

This is a research prototype. Retrieval quality has not been validated as a clinical tool. Keep the held-out test split untouched during tuning.