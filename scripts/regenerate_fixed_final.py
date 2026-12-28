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

# Leak and Trigger terms
STOP_TERMS = ['VDRL', 'TPHA', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3', 'Venereal Disease Research', 'Treponema pallidum hemagglutination assay']
LEAK_TRIGGER_TERMS = ['biops', 'patholog', 'histolog', 'immunohisto', 'FNAC', 'resect', 'surg', 'therap', 'treated', 'follow-up', 'chemotherap', 'stage', 'nephrectomy', 'laparotomy', 'gastrectomy', 'excision', 'IHC', 'origin', 'clinical diagnosis of', 'diagnosis of', 'diagnosed as', 'was made', 'radiological diagnosis of']
DIAG_TERMS = ['carcinoma', 'lymphoma', 'suspected', 'non-M3 AML']

def process_case(cid):
    d = bench[cid]
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')
    sentences = d['query']['sentences']
    filtered_sents = []

    for s in sentences:
        s_text = s['text']
        s_lower = s_text.lower()
        if any(term in s_lower for term in LEAK_TRIGGER_TERMS):
            break
        filtered_sents.append(s_text)

    masked_text = ' '.join(filtered_sents)

    # Apply Masking to current text
    if cid in ['PMC11745285_01', 'PMC11683255_01', 'PMC11742370_01', 'PMC11706713_01', 'PMC11664618_01', 'PMC11573806_01']:
        masked_text = re.sub(r'clinical diagnosis of .*?\.', "[diagnosis withheld].", masked_text, flags=re.IGNORECASE)
        masked_text = re.sub(r'a diagnosis of .*? was confirmed', "[diagnosis withheld]", masked_text, flags=re.IGNORECASE)
        masked_text = re.sub(r'radiological diagnosis of .*?\.', "[diagnosis withheld].", masked_text, flags=re.IGNORECASE)

    # FINAL CLEANSE of all Leak Terms from input text
    for term in STOP_TERMS + DIAG_TERMS + [gold_diag]:
        if term and len(term) > 2:
            masked_text = re.sub(r'\b' + re.escape(term) + r'\b', '[diagnosis withheld]', masked_text, flags=re.IGNORECASE)

    if len(masked_text.strip()) < 300: return None

    # Double check for leftover specific terms like "UAT" from your error
    masked_text = re.sub(r'\bUAT\b', '[diagnosis withheld]', masked_text, flags=re.IGNORECASE)

    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0]) if not ai_rows.empty and 'diagnosis' in ai_rows.columns else 'Not applicable'
    diffs = ai_rows['differential'].dropna().tolist() if not ai_rows.empty and 'differential' in ai_rows.columns else []

    d1 = str(diffs[0]).replace("[", "").replace("]", "").replace("'", "") if len(diffs) > 0 else "Not applicable"
    d2 = str(diffs[1]).replace("[", "").replace("]", "").replace("'", "") if len(diffs) > 1 else "Not applicable"
    top3 = f"1. {ai_top}\n2. {d1}\n3. {d2}"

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

# RE-GENERATE FILES
with pd.ExcelWriter('Round1_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': ['Blind clinical assessment. Provide own diagnosis based on masked history and imaging.']}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame([{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'Own Diagnosis': ''} for c in valid_cases]).to_excel(writer, sheet_name='Round1', index=False)

with pd.ExcelWriter('Round2_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': ['AI validation. Grade the AI top-3 and reasoning against the validated diagnosis.']}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame([{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'AI top diagnosis': c['top'], 'AI top 3': c['top3'], 'AI retrieved cases': c['retrieved'], 'AI reasoning': c['reason'], 'Validated diagnosis': c['gold'], 'Main Diagnosis': '', 'Top 3 Correct': '', 'Imaging Findings': '', 'Cited Cases': '', 'Reasoning Score': '', 'Harm': '', 'Comments': ''} for c in valid_cases]).to_excel(writer, sheet_name='Round2', index=False)

# Formatting
for fname in ['Round1_Doctor_1.xlsx', 'Round2_Doctor_1.xlsx']:
    wb = openpyxl.load_workbook(fname)
    ws = wb['Round2'] if 'Round2_Doctor' in fname else wb['Round1']
    for row in ws.iter_rows():
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical='top')
    ws.freeze_panes = 'A2'
    for i in range(1, ws.max_column + 1): ws.column_dimensions[get_column_letter(i)].width = 25
    if 'Round2_Doctor' in fname:
        for col, formula in {'I': '"same,related,other"', 'J': '"yes,no"', 'K': '"correct,partly wrong,invented,not applicable"', 'L': '"relevant,partly,misleading,not applicable"', 'M': '"1,2,3,4,5"', 'N': '"none,minor,serious"'}.items():
            dv = DataValidation(type="list", formula1=formula, allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}51")
    wb.save(fname)

print("SUCCESS: RE-GENERATED FILES WITH STRICT LEAK REMOVAL (including UAT).")
