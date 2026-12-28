import pandas as pd
import json
import os
import datetime
from pathographrag.radiology_retrieval import RadiologyRetriever
from pathographrag.llm import generate_diagnosis  # Assuming this is your pipeline entry point

# Configuration
INPUT_FILE = 'Round1_Doctor_1.xlsx'
OUTPUT_FILE = 'outputs.csv'
LEAK_TERMS = ['VDRL', 'TPHA', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3',
              'Venereal Disease Research', 'mucocele', 'chordoma', 'plasmacytoma']

def run_local_pipeline():
    df = pd.read_excel(INPUT_FILE, sheet_name='Round1')
    results = []

    # Load model settings and graph
    # Replace with your actual paths
    graph = json.load(open('data/interim/07_radiology_graph_pilot/graph.json'))
    retriever = RadiologyRetriever(graph)

    for _, row in df.iterrows():
        case_id = row['Case ID']
        masked_text = row['Masked case text']

        # 1. Leak Check
        for term in LEAK_TERMS:
            if term.lower() in masked_text.lower():
                raise ValueError(f"LEAK DETECTED in {case_id}: {term}")

        # 2. Retrieval (Excluding same-case/article)
        # Assuming query object construction matches your pipeline
        query = {"text": masked_text}
        retrieved = retriever.search(query, top_n=5)
        # Filter same case/article (e.g. PMC1234567_01 vs PMC1234567_02)
        filtered_retrieved = [
            r for r in retrieved
            if r['case_id'] != case_id and r['case_id'].split('_')[0] != case_id.split('_')[0]
        ]

        # 3. Model Inference (Call your pipeline function)
        # Ensure it only receives masked_text and filtered_retrieved
        ai_response = generate_diagnosis(masked_text, filtered_retrieved)

        # 4. Format Output
        top_diagnoses = ai_response.get('top_3', []) # Ensure this is a list of 3
        reasoning = ai_response.get('reasoning', 'Not available')

        results.append({
            'Case ID': case_id,
            'Exact input text': masked_text,
            'Top Diagnosis': top_diagnoses[0] if len(top_diagnoses) > 0 else "Not available",
            'Differential 2': top_diagnoses[1] if len(top_diagnoses) > 1 else "Not available",
            'Differential 3': top_diagnoses[2] if len(top_diagnoses) > 2 else "Not available",
            'Retrieved Cases': ", ".join([r['case_id'] for r in filtered_retrieved]),
            'Reasoning': reasoning,
            'Model': 'Qwen2.5-72B-Instruct',
            'Run Date': datetime.datetime.now().isoformat()
        })

    pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)

if __name__ == "__main__":
    run_local_pipeline()
