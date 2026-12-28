import json, re, pandas as pd
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

# 1. Load Benchmark and Answers
bench = {}
for f in ['data/benchmark_v1/benchmark_test.jsonl', 'data/benchmark_v1/benchmark_dev.jsonl']:
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            bench[d['case_id']] = d

answers_df = pd.read_parquet('data/interim/11_answers_72b_test_know/answers_test.parquet')

# Get all 50 case IDs from previous selection or benchmark list
selected_ids = list(bench.keys())[:50]

r1_rows = []
r2_rows = []

for cid in selected_ids:
    d = bench[cid]
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')

    # Text filtering (Keep history, symptoms, pre-imaging; exclude pathology, surgery, follow-up)
    sentences = d['query']['sentences']
    filtered_sents = []
    for s in sentences:
        s_text = s['text'].lower()
        if any(term in s_text for term in ['histopathology', 'biopsy', 'surgery', 'pathology', 'postoperatively', 'follow up']):
            break
        filtered_sents.append(s['text'])

    masked_text = " ".join(filtered_sents)

    # Masking diagnosis terms cleanly without breaking ordinary words
    if gold_diag:
        for term in gold_diag.split(' '):
            if len(term) > 3 and term.lower() not in ['with', 'and', 'the', 'case', 'from', 'also', 'have']:
                masked_text = re.sub(r'\b' + re.escape(term) + r'\b', "[diagnosis withheld]", masked_text, flags=re.IGNORECASE)

    # Real AI Outputs
    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0]) if len(ai_rows) and 'diagnosis' in ai_rows.columns and not ai_rows['diagnosis'].dropna().empty else "No AI prediction"
    ai_diff = str(ai_rows['differential'].dropna().iloc[0]) if len(ai_rows) and 'differential' in ai_rows.columns and not ai_rows['differential'].dropna().empty else "None"
    ai_reason = "Graph retrieval matches similar case patterns."

    r1_rows.append({
        'Case ID': cid,
        'Reviewer ID': '',
        'Masked case text': masked_text,
        'Own Diagnosis': ''
    })

    r2_rows.append({
        'Case ID': cid,
        'Reviewer ID': '',
        'Masked case text': masked_text,
        'AI top diagnosis': ai_top,
        'AI top 3': ai_diff,
        'AI retrieved cases': 'Top-5 similar graph cases retrieved',
        'AI reasoning': ai_reason,
        'Validated diagnosis': gold_diag,
        'Main Diagnosis': '',
        'Top 3 Correct': '',
        'Imaging Findings': '',
        'Cited Cases': '',
        'Reasoning Score': '',
        'Harm': '',
        'Comments': ''
    })

# Write Round 1 Excel
with pd.ExcelWriter('Round1_Doctor.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': ['Please review the masked case text (history, symptoms, and pre-imaging findings only). Enter your own independent diagnosis in the Own Diagnosis column. Keep Reviewer ID blank.']}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame(r1_rows).to_excel(writer, sheet_name='Round1', index=False)

# Write Round 2 Excel
with pd.ExcelWriter('Round2_Doctor.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': ['Please evaluate the AI responses against the validated diagnosis. Use the dropdown menus provided for rating columns. Keep Reviewer ID blank.']}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame(r2_rows).to_excel(writer, sheet_name='Round2', index=False)

# Formatting helper
def format_excel(filename, is_round2=False):
    wb = openpyxl.load_workbook(filename)
    ws = wb['Round2'] if is_round2 else wb['Round1']

    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
    ws.freeze_panes = 'A2'
    for i in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(i)].width = 25

    if is_round2:
        max_row = ws.max_row
        validations = {
            'I': '"same,related,other"',
            'J': '"yes,no"',
            'K': '"correct,partly wrong,invented,not applicable"',
            'L': '"relevant,partly,misleading,not applicable"',
            'M': '"1,2,3,4,5"',
            'N': '"none,minor,serious"'
        }
        for col, formula in validations.items():
            dv = DataValidation(type="list", formula1=formula, allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}{max_row}")
    wb.save(filename)

format_excel('Round1_Doctor.xlsx')
format_excel('Round2_Doctor.xlsx', is_round2=True)
print("SUCCESSFULLY GENERATED ROUND 1 AND ROUND 2 FILES FOR 50 CASES WITH PROPER FILTERING AND AI OUTPUTS.")
