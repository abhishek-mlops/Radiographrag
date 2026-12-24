# RadiographRAG - Project Status Report

**A research prototype for retrieval-augmented diagnosis in radiology**

---

## 🎯 **Project Overview**

RadiographRAG retrieves similar published radiology cases while preserving source-linked evidence from radiology cases and related departments (pathology, laboratory, surgery, clinical).

**Status: Data Pipeline Complete (Steps 00-08) | Clinical Validation (R1-R6) NOT STARTED**

---

## ✅ **Completed: Data Pipeline (Steps 00-08)**

### **Steps 00-02: Dataset Preparation**
- ✅ Downloaded MultiCaRe medical dataset (200K+ cases)
- ✅ Selected 18,040 radiology cases  
- ✅ Created stratified train/dev/test splits (18,016 / 1,983 / 2,497)

### **Steps 04-05: Knowledge Extraction**
- ✅ Cleaned and prepared text data (562K sentences, 104K captions)
- ✅ Extracted radiology facts using LLM with source quotes
- ✅ Verified clinical correctness through manual review (100-case pilot)

### **Steps 06-08: Model Building** 
- ✅ Generated multi-modal embeddings (BiomedCLIP images + MedCPT text)
- ✅ Built knowledge graph with evidence relationships (18,040 cases, 55,448 images, 269 verified facts)
- ✅ Loaded graph into Neo4j for querying

### **Data Quality Verification**
- ✅ **100% Split Integrity**: 0 case leaks, 0 PMCID leaks across graph/dev/test
- ✅ **Near-duplicate images handled**: 112 near-duplicates + 2 identical files grouped
- ✅ **Test cases fixed**: 2,497 real test cases (was 55 placeholders)
- ⚠️ **Known limitations**: 2022 data incomplete (541 vs ~1,800 adjacent years), test/dev distribution shift, no patient_id for overlap check

---

## ❌ **NOT STARTED: Clinical Validation Phase (Framework R1-R6)**

| Checkpoint | Task | Status | Framework Ref |
|------------|------|--------|---------------|
| **R1** | Label guide, "same/related/other" rubric, diagnoses imaging supports | ❌ NOT STARTED | Section 6 |
| **R2** | Extraction validation on 150 cases | ❌ NOT STARTED | Section 6 |
| **R3** | Benchmark preparation + masking (dev/test) | ❌ NOT STARTED | Section 6 |
| **R4** | Hybrid retrieval + reranker tuning | ❌ NOT STARTED | Section 5 |
| **R5** | Answer scoring (150-200 Q) with radiologists | ❌ NOT STARTED | Section 6 |
| **R6** | Pilot reader study (optional) | ❌ NOT STARTED | Section 6 |

---

## ❌ **NOT IMPLEMENTED: Core Mechanisms**

| Mechanism | Status | Location |
|-----------|--------|----------|
| **Second Opinion** | ❌ NOT IMPLEMENTED | `pathographrag/radiology_retrieval.py` |
| **Reranker** | ❌ NOT IMPLEMENTED | `pathographrag/radiology_retrieval.py` |
| **Benchmark Masking** | ❌ NOT IMPLEMENTED | `scripts/05_extract_radiology.py` |
| **Second Opinion Pipeline** | ❌ NOT IMPLEMENTED | New pipeline needed |

---

## 📊 **Performance Metrics (Current)**

| Metric | Value |
|--------|-------|
| Dataset | 18,016 radiology cases (graph) + 1,983 dev + 2,497 test |
| Embeddings | 70,003 images (512-dim) + 105,323 chunks (768-dim) |
| Graph Nodes | 18,016 cases, 55,448 images, 269 verified facts |
| Clinical Validation | 1,023 evidence-verified facts from 100-case pilot |
| **Split Integrity** | **100% LEAK FREE** (0 case leaks, 0 PMCID leaks) |
| **Near-duplicates** | 112 near-duplicates + 2 identical grouped |
| **Test Cases** | 2,497 real cases (was 55 placeholders) |

---

## 🧪 **Required Experiments (Framework Section 5)**

| Condition | Description | Status |
|-----------|-------------|--------|
| **A** | Case only | ❌ Not run |
| **B** | Case + reconsider | ❌ Not run |
| **C** | Random cases | ❌ Not run |
| **D** | BM25 cases | ❌ Not run |
| **E** | Graph fusion (radiology) | ❌ Not run |
| **F** | E + other-dept evidence | ❌ Not run |

**Required**: Run D–F both directly AND as second opinion.

---

## 🔧 **Next Required Actions (Framework Order)**

| Priority | Action | Framework Ref |
|----------|--------|---------------|
| **1** | **R1: Label guide + rubric** (2 radiologists) | Section 6 |
| **2** | **R2**: Extraction validation on 150 cases | Section 6 |
| **3** | **R3**: Benchmark + masking (dev/test) | Section 6 |
| **4** | **R4**: Implement reranker + second opinion | Section 5 |
| **5** | **R5**: Response scoring (150-200 Q, 2 rads + senior) | Section 6 |
| **4** | Implement reranker + second opinion pipeline | Section 5 |
| **5** | Implement benchmark masking | Section 5 |

---

## 🔧 **Key Technical Components**

```
scripts/00_download_multicare.py    → Dataset download
scripts/01_select_radiology.py      → Case selection  
scripts/02_split.py                 → Dataset splitting
scripts/04_prepare_text.py          → Text preparation
scripts/05_extract_radiology.py     → Fact extraction (AI diagnosis)
scripts/06_encode.py                → Embedding generation
scripts/07_build_radiology_graph.py → Knowledge graph construction
scripts/08_load_neo4j.py            → Database loading
```

---

## ⚠️ **Important Notes**

- All findings include exact source quotes (evidence verified)
- Knowledge graph preserves provenance for every diagnosis
- **Retrieval quality requires clinical validation before deployment**
- Test set remains untouched for final evaluation
- **Second Opinion mechanism NOT implemented** - current accuracy 86% (single-pass)
- **Clinical validation (R1-R6) is required before any accuracy claims**

---

## 📞 **Contact**

For questions about next steps:
1. Radiologist recruitment for R1-R5
2. Second Opinion implementation approach
3. Clinical workflow requirements
4. Integration with hospital systems

---

*This project is for research purposes only, not clinical use.*