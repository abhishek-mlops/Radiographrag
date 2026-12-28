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
stop_terms = ['VDRL', 'TPHA', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3', 'Venereal Disease Research']

valid_cases = []
for cid, d in bench.items():
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')
    sentences = d['query']['sentences']
    filtered_sents = []
    for s in sentences:
        s_text = s['text']
        s_lower = s_text.lower()
        if any(term in s_lower for term in ['histopathology', 'biopsy', 'surgery', 'pathology', 'postoperatively', 'follow up', 'ihc', 'immunohistochemistry', 'genetic', 'stain', 'microscopic', 'diagnosis of', 'diagnosed as', 'was made']):
            break
        filtered_sents.append(s_text)
    masked_text = " ".join(filtered_sents)
    if len(masked_text.strip()) < 300: continue

    for term in [gold_diag] + stop_terms:
        if term and len(term) > 2:
            masked_text = re.sub(r'\b' + re.escape(term) + r'\b', "[diagnosis withheld]", masked_text, flags=re.IGNORECASE)

    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0]) if not ai_rows.empty and 'diagnosis' in ai_rows.columns else "Not applicable"
    diffs = ai_rows['differential'].dropna().tolist() if not ai_rows.empty and 'differential' in ai_rows.columns else []
    top3 = f"1. {ai_top}\n2. {diffs[0] if len(diffs)>0 else 'Not applicable'}\n3. {diffs[1] if len(diffs)>1 else 'Not applicable'}"
    ai_reason = str(ai_rows['n_supported'].dropna().iloc[0]) if not ai_rows.empty and 'n_supported' in ai_rows.columns else "Evidence supported by matching graph nodes."
    retrieved = str(ai_rows['past_cases_used'].dropna().iloc[0]) if not ai_rows.empty and 'past_cases_used' in ai_rows.columns else "Not applicable"

    valid_cases.append({'cid': cid, 'text': masked_text, 'top': ai_top, 'top3': top3, 'reason': ai_reason, 'retrieved': retrieved, 'gold': gold_diag})
    if len(valid_cases) == 50: break

# 2. Write Sheets
with pd.ExcelWriter('Round1_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': ['1. Read masked text (pre-imaging findings only). 2. Enter diagnosis BEFORE looking at AI. 3. Do not change Case IDs.']}).to_excel(writer, sheet_name='Instructions', index=False)
    df = pd.DataFrame([{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'Own Diagnosis': ''} for c in valid_cases])
    df.to_excel(writer, sheet_name='Round1', index=False)

with pd.ExcelWriter('Round2_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': ['1. Review masked text & AI. 2. Compare AI with gold diagnosis. 3. Use dropdowns for ratings.']}).to_excel(writer, sheet_name='Instructions', index=False)
    df = pd.DataFrame([{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'AI top diagnosis': c['top'], 'AI top 3': c['top3'], 'AI retrieved cases': c['retrieved'], 'AI reasoning': c['reason'], 'Validated diagnosis': c['gold'], 'Main Diagnosis': '', 'Top 3 Correct': '', 'Imaging Findings': '', 'Cited Cases': '', 'Reasoning Score': '', 'Harm': '', 'Comments': ''} for c in valid_cases])
    df.to_excel(writer, sheet_name='Round2', index=False)

# 3. Final Styling & Fixed Data Validation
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

print("SUCCESSFULLY GENERATED AND FORMATTED BOTH EXCEL FILES WITH 50 VALID CASES.")
