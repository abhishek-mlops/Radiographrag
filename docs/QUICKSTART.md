# Quick Start Guide

Get started with RadiographRAG in 5 minutes.

## Prerequisites

```bash
pip install -r requirements.txt
# For GPU: pip install -r requirements-gpu.txt
```

## Verify Your Setup

```bash
python3 -c "from pathographrag.radiology_retrieval import RadiologyRetriever; print('Setup OK!')"
```

## Quick Smoke Test

If you have the pilot data:

```bash
# Generate embeddings for a small sample
python scripts/06_encode.py --domain radiology --limit 3 --device cuda:0

# Build a pilot knowledge graph
python scripts/07_build_radiology_graph.py \
    --selection-dir data/interim/01_radiology \
    --text-dir data/interim/04_radiology_text \
    --split-dir data/interim/02_radiology_split \
    --extract-dir data/interim/05_radiology_extract_qwen14b_pilot100 \
    --encode-dir data/interim/06_radiology_encode \
    --out-dir data/interim/07_radiology_graph_pilot
```

## Test Retrieval

```python
from pathographrag.graph import read_graph
from pathographrag.radiology_retrieval import RadiologyRetriever
import numpy as np

# Load existing data
graph = read_graph('data/interim/07_radiology_graph_pilot')
image_emb = np.load('data/interim/06_radiology_encode/images_biomedclip.npy')
chunk_emb = np.load('data/interim/06_radiology_encode/chunks_medcpt.npy')

# Create retriever
retriever = RadiologyRetriever(graph, image_embeddings=image_emb, chunk_embeddings=chunk_emb)

# Run a search
results = retriever.search({'text': 'lung nodule'}, top_n=3)
for r in results:
    print(f"Case: {r['case_id']}")
    print(f"Diagnosis: {r['final_diagnosis']}")
    print(f"Evidence: {len(r['findings'])} findings")
    print()
```

## Full Pipeline

For the complete pipeline, see [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md).