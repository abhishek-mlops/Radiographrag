# Radiology GraphRAG: framework for continuing PathoGraphRAG

*Prepared 2026-12-22. Base: the PathoGraphRAG manuscript. Data: MultiCaRe only (MIMIC is not used).*

The next paper should be a **radiology-led version with pathology-confirmed past cases**. Most of the PathoGraphRAG pipeline can be reused. Radiologists are needed at six points (R1–R6); the review of the model's responses is R5.

## 1. What the PathoGraphRAG results mean for this study

| Result in the manuscript | What to do in radiology |
|---|---|
| As a second opinion, graph cases and BM25 cases gave about the same accuracy | Show where the graph adds value; copying the pipeline is not enough |
| Gains came only when the diagnosis was in the knowledge base (73.8% of questions) | Report coverage, and tell the model to say when no past case fits |
| With the right case shown, the 72B second opinion still stayed wrong on 77 questions | Add a reranker and a comparison of the top candidates |
| The language model never saw the images | Add a vision-language model |
| 10 of 50 audited questions still partly named the diagnosis | Use stricter masking, checked by radiologists |

**Fix before submitting the pathology paper:** Section 3.1 says all design decisions used the dev split, but Section 3.5 says the masking rules were developed on test questions. Disclose this clearly. In radiology, develop masking on dev only.

## 2. Research question

*Given the images and what was known at the time of imaging, do similar past cases with confirmed diagnoses improve a model's diagnosis?*

## 3. How to use other departments' data

| Same-patient information | New case (query) | Past cases (knowledge base) |
|---|---|---|
| Age, sex, history, symptoms | Yes | Yes |
| Labs, ECG or endoscopy done **before** imaging | Yes | Yes |
| Pathology, markers, surgery, treatment response | **No, this leaks the answer** | **Yes, as confirmation** |

This is where the finished pathology work fits. Match its cases to radiology cases by `case_id`, then reuse the extracted markers, findings and diagnoses. Count this overlap first, because it decides how strong the cross-department part can be.

## 4. Framework

1. **Cases and split.** Keep cases with real radiology images and a stated final diagnosis.
   - Use one article-level split for both projects.
   - Keep the pathology test articles out of the radiology knowledge base, and radiology test articles out of the pathology knowledge base.
2. **Extraction.** Treat imaging signs as markers were treated: modality + sequence or phase + sign + value, such as "T2: hyperintense" or "arterial enhancement: absent".
   - The same/opposite scoring then carries over directly.
   - Add anatomy, side, size, certainty, source quote, and time (before, at or after imaging).
3. **Graph.** Link Case → Study → Image → Sign → Anatomy → Diagnosis. Add a "confirmed by" link to pathology, surgery or follow-up. Use RadLex for signs and keep MeSH for diagnoses.
4. **Benchmark.** Set the cut-off at the last imaging before the definitive diagnosis, and hide everything after it. Also mask interpretations such as "MRI suggests X", and check for text burned into images.
5. **Retrieval.** Keep the four retrievers and rank fusion, but replace CONCH with a radiology-capable encoder chosen on dev. Then add the reranker.
6. **Answer.** Return a main diagnosis, the top three differentials, supporting and opposing findings, cited past cases and a suggested next test.
7. **Scoring.** Report top-1 and top-3 accuracy, since imaging often cannot settle the exact histological type. Use a judge model that is not also being tested.

## 5. Experiments

| Condition | What it tests |
|---|---|
| A. Case only | Baseline |
| B. Case only, model asked to reconsider | Is the gain just from asking twice? |
| C. Second opinion with random past cases | Does similarity matter? |
| D. BM25 cases | Simple RAG |
| E. Graph fusion, radiology evidence only | Value of the graph |
| F. E + other-department evidence in past cases | **Value of other departments** |

Run D–F both directly and as a second opinion. Separately, run the query with and without history and labs.

**Primary tests:** F vs A and F vs E. Fix direct or second-opinion use on dev beforehand.

**Test size:** power was simulated from the PathoGraphRAG results (exact McNemar test, two-sided alpha 0.025).

| Comparison the effect was taken from | Questions | Power |
|---|---:|---:|
| Second opinion vs question only, Qwen2.5-72B | 648 | 89% |
| Second opinion, graph cases vs BM25 cases, Qwen2.5-14B | 648 | 16% |
| Second opinion, graph cases vs BM25 cases, Qwen2.5-14B | 1,500 | 43% |

F vs E may be as small as the graph-versus-BM25 gap, so estimate it on dev first.

## 6. Where radiologists are needed

| Point | What they review | Suggested size | Continue if |
|---|---|---|---|
| **R1. Label guide** | Sign list, "same/related/other" rubric, which diagnoses imaging can support | 2 radiologists, 30–50 cases | Rubric agreed |
| **R2. Extraction** | Sign, side, certainty and timing against the source | 150 cases | ≥90% correct |
| **R3. Benchmark** | Leaks, correct diagnosis, whether the case is answerable | 100 dev for tuning, then 150 unseen test | Leaks ≤5% |
| **R4. Retrieval** | Are the top five past cases truly similar? Hide the retrieval method | 100 questions | Agreement reported |
| **R5. Responses** | The model's final answers | 150–200 questions | Scorer agreement ≥90% |
| **R6. Reader study** | Radiologists diagnose with and without the system | Pilot: 4–6 readers, 40 cases | Pilot sets the full size |

The sizes and limits are suggestions. At 90% correct, 150 cases give a 95% CI of about 84–94%. **R1, R3 and R5 are essential** for the paper; R6 could be a separate one.

### Response review form (R5)

Hide the model and condition, and randomise the order. Radiologists first give their own diagnosis from the case, then see the response and grade it.

| Item | Grade |
|---|---|
| Question ID / reviewer ID | |
| Reviewer's own diagnosis (before seeing the response) | |
| 1. Main diagnosis | same / related / other |
| 2. Correct diagnosis in the top three | yes / no |
| 3. Imaging findings | correct / partly wrong / invented |
| 4. Cited past cases | relevant / partly / misleading |
| 5. Reasoning supported by evidence | 1–5 |
| 6. Possible harm if followed | none / minor / serious |
| 7. Free comment | |

Use **two radiologists independently, plus a senior third** for disagreements. Match subspecialty where possible, and report weighted kappa. The earlier reviewer was a general physician, which will not be enough here.

Ask the ethics committee before R6, because the readers become study participants.

## 7. Order of work

- [ ] Count the case overlap and fix the shared split
- [ ] Do R1, then extraction and R2
- [ ] Build and freeze the benchmark with R3
- [ ] Tune on dev and do R4
- [ ] Write down the analysis plan and run the test once
- [ ] Do R5, write the paper, then pilot R6

## 8. Main risk and open question

- **Risk:** few cases may have both radiology and pathology. If so, focus on tumours, where biopsy confirmation is most common.
- **To decide:** how many radiologists are available, and for how many hours each. This determines whether R4 and R6 belong in this paper.
