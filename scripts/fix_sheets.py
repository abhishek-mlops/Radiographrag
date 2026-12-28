import json, re, pandas as pd
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

# 1. Load Data
bench = {}
for f in ['data/benchmark_v1/benchmark_test.jsonl', 'data/benchmark_v1/benchmark_dev.jsonl']:
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            bench[d['case_id']] = d

answers_df = pd.read_parquet('data/interim/11_answers_72b_test_know/answers_test.parquet')

# Leak Terms and Specific removals
stop_terms = ['VDRL', 'TPHA', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3', 'Venereal Disease Research', 'Treponema pallidum hemagglutination assay']
leak_trigger_terms = ['biops', 'patholog', 'histolog', 'immunohisto', 'FNAC', 'resect', 'surg', 'therap', 'treated', 'follow-up', 'chemotherap', 'stage', 'nephrectomy', 'laparotomy', 'gastrectomy', 'excision', 'IHC', 'origin', 'clinical diagnosis of', 'diagnosis of', 'diagnosed as', 'was made', 'radiological diagnosis of']
diag_terms = ['carcinoma', 'lymphoma', 'suspected', 'non-M3 AML']

def process_case(cid):
    d = bench[cid]
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')
    sentences = d['query']['sentences']
    filtered_sents = []

    for s in sentences:
        s_text = s['text']
        s_lower = s_text.lower()
        if any(term in s_lower for term in leak_trigger_terms):
            break
        filtered_sents.append(s_text)

    masked_text = ' '.join(filtered_sents)

    # Specific removals logic
    if cid in ['PMC11745285_01', 'PMC11683255_01', 'PMC11742370_01', 'PMC11706713_01', 'PMC11664618_01', 'PMC11573806_01']:
        masked_text = re.sub(r'clinical diagnosis of .*?\.', "[diagnosis withheld].", masked_text, flags=re.IGNORECASE)
        masked_text = re.sub(r'a diagnosis of .*? was confirmed', "[diagnosis withheld]", masked_text, flags=re.IGNORECASE)
        masked_text = re.sub(r'radiological diagnosis of .*?\.', "[diagnosis withheld].", masked_text, flags=re.IGNORECASE)

    if len(masked_text.strip()) < 300: return None

    mask_list = [gold_diag] + stop_terms + diag_terms
    for term in mask_list:
        if term and len(term) > 2:
            masked_text = re.sub(r'\b' + re.escape(term) + r'\b', '[diagnosis withheld]', masked_text, flags=re.IGNORECASE)

    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0]) if not ai_rows.empty and 'diagnosis' in ai_rows.columns else 'Not applicable'
    diffs = ai_rows['differential'].dropna().tolist() if not ai_rows.empty and 'differential' in ai_rows.columns else []

    top3 = f"1. {ai_top}\n2. {str(diffs[0]).strip('[]\'') if len(diffs)>0 else 'Not applicable'}\n3. {str(diffs[1]).strip('[]\'') if len(diffs)>1 else 'Not applicable'}"

    # Reasoning logic - check if it's a number or real text
    raw_reason = str(ai_rows['n_supported'].dropna().iloc[0]) if not ai_rows.empty and 'n_supported' in ai_rows.columns else 'Not available'
    ai_reason = raw_reason if raw_reason and not raw_reason.isdigit() else "Not available"
    retrieved = str(ai_rows['past_cases_used'].dropna().iloc[0]) if not ai_rows.empty and 'past_cases_used' in ai_rows.columns else "Not applicable"

    return {'cid': cid, 'text': masked_text, 'top': ai_top, 'top3': top3, 'reason': ai_reason, 'retrieved': retrieved, 'gold': gold_diag}

valid_cases = []
for cid in list(bench.keys()):
    if cid in ['PMC11748307_01', 'PMC11745285_01', 'PMC11683255_01', 'PMC11742370_01', 'PMC11706713_01', 'PMC11664618_01', 'PMC11573806_01']: continue
    p = process_case(cid)
    if p: valid_cases.append(p)
    if len(valid_cases) == 50: break

print("--- 4. AI RETRIEVED / REASONING (3 cases) ---")
for c in valid_cases[:3]:
    print(f"CASE: {c['cid']}")
    print(f"Retrieved: {c['retrieved']}")
    print(f"Reasoning: {c['reason']}")

print("\n--- 5. AI TOP 3 (3 cases) ---")
for c in valid_cases[:3]:
    print(f"CASE: {c['cid']}\n{c['top3']}")

print("\n--- 7. INPUT GIVEN TO MODEL (3 cases) ---")
for c in valid_cases[:3]:
    print(f"CASE: {c['cid']}\n{c['text'][:300]}...")
