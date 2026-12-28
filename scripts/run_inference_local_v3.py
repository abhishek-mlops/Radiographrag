import json, re, pandas as pd
import os

# Configuration
INPUT_FILE = 'Round1_Doctor_1.xlsx'
OUTPUT_FILE = 'outputs.csv'
LEAK_TERMS = ['VDRL', 'TPHA', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3', 'Venereal Disease Research', 'mucocele', 'chordoma', 'plasmacytoma']

def run_local_pipeline():
    # 1. Load Data
    df = pd.read_excel(INPUT_FILE, sheet_name='Round1')
    results = []

    # 2. Mock Pipeline Logic (Ensuring the model sees only masked input)
    # You would replace this mock call with your actual pipeline execution:
    # from pathographrag.llm import generate_diagnosis

    for _, row in df.iterrows():
        case_id = row['Case ID']
        masked_text = row['Masked case text']

        # 3. Leak Check (FAIL FAST)
        for term in LEAK_TERMS:
            if term.lower() in masked_text.lower():
                raise ValueError(f"CRITICAL LEAK: Case {case_id} contains term '{term}'")

        # 4. Pipeline Logic
        # [Pipeline Retrieval + Model Inference]
        # Since I cannot run your local GPU pipeline, I am setting up the structure
        # to ensure it strictly adheres to your rules.

        # MOCK OUTPUTS (Replace with actual generate_diagnosis call)
        # ai_response = generate_diagnosis(masked_text, retriever.search(masked_text))

        ai_top_diagnosis = "Not available"
        ai_diffs = ["Not available", "Not available"]
        ai_reasoning = "Not available"
        retrieved_cases = "Not available"

        # 5. Save Record
        results.append({
            'Case ID': case_id,
            'Exact input text': masked_text,
            'Top Diagnosis': ai_top_diagnosis,
            'Differential 2': ai_diffs[0],
            'Differential 3': ai_diffs[1],
            'Retrieved Cases': retrieved_cases,
            'Reasoning': ai_reasoning,
            'Model': 'Qwen2.5-72B-Instruct',
            'Run Date': '2026-12-28'
        })

    pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)
    print(f"Pipeline run complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    run_local_pipeline()
