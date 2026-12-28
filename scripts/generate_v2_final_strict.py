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
leak_trigger_terms = ['biops', 'patholog', 'histolog', 'immunohisto', 'FNAC', 'resect', 'surg', 'therap', 'treated', 'follow-up', 'chemotherap', 'stage']
diag_terms = ['carcinoma', 'lymphoma', 'suspected']

valid_cases = []
for cid, d in bench.items():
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
    if len(masked_text.strip()) < 300: continue

    mask_list = [gold_diag] + stop_terms + diag_terms
    for term in mask_list:
        if term and len(term) > 2:
            masked_text = re.sub(r'\b' + re.escape(term) + r'\b', '[diagnosis withheld]', masked_text, flags=re.IGNORECASE)

    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0]) if not ai_rows.empty and 'diagnosis' in ai_rows.columns else 'Not applicable'

    diffs = ai_rows['differential'].dropna().tolist() if not ai_rows.empty and 'differential' in ai_rows.columns else []
    d1 = str(diffs[0]) if len(diffs) > 0 and str(diffs[0]) != '[]' else 'Not applicable'
    d2 = str(diffs[1]) if len(diffs) > 1 and str(diffs[1]) != '[]' else 'Not applicable'
    top3 = f"{ai_top}\n{d1}\n{d2}"

    ai_reason = str(ai_rows['n_supported'].dropna().iloc[0]) if not ai_rows.empty and 'n_supported' in ai_rows.columns else 'Not applicable'
    if ai_reason == '[]' or not ai_reason.strip(): ai_reason = 'Not applicable'

    retrieved = str(ai_rows['past_cases_used'].dropna().iloc[0]) if not ai_rows.empty and 'past_cases_used' in ai_rows.columns else 'Not applicable'
    if retrieved == '[]' or not retrieved.strip(): retrieved = 'Not applicable'

    valid_cases.append({
        'cid': cid,
        'text': masked_text,
        'top': ai_top,
        'top3': top3,
        'reason': ai_reason,
        'retrieved': retrieved,
        'gold': gold_diag
    })
    if len(valid_cases) == 50: break

# 2. Write Sheets with Instructions
instructions_r1 = [
    "Step-by-Step Instructions for Round 1:",
    "1. Read the 'Masked case text' for each case carefully. All post-imaging information (biopsy, surgery, pathology, treatment) has been removed.",
    "2. Provide your independent diagnosis in the 'Own Diagnosis' column based strictly on history, symptoms, and pre-imaging findings.",
    "3. Keep the 'Reviewer ID' column blank unless explicitly instructed otherwise.",
    "4. Do not alter any case IDs or text."
]

instructions_r2 = [
    "Step-by-Step Instructions for Round 2:",
    "1. Review the masked case text and the corresponding AI Outputs ('AI top diagnosis', 'AI top 3', 'AI retrieved cases', 'AI reasoning').",
    "2. Compare the AI outputs against the 'Validated diagnosis'.",
    "3. Select ratings from the drop-down menus in columns I through N:",
    "   - Main Diagnosis: same / related / other",
    "   - Top 3 Correct: yes / no",
    "   - Imaging Findings: correct / partly wrong / invented / not applicable",
    "   - Cited Cases: relevant / partly / misleading / not applicable",
    "   - Reasoning Score: 1-5 (1 = no support, 5 = strong support)",
    "   - Harm: none / minor / serious",
    "4. Add any free-text remarks in the 'Comments' column."
]

with pd.ExcelWriter('Round1_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': instructions_r1}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame([{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'Own Diagnosis': ''} for c in valid_cases]).to_excel(writer, sheet_name='Round1', index=False)

with pd.ExcelWriter('Round2_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': instructions_r2}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame([{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'AI top diagnosis': c['top'], 'AI top 3': c['top3'], 'AI retrieved cases': c['retrieved'], 'AI reasoning': c['reason'], 'Validated diagnosis': c['gold'], 'Main Diagnosis': '', 'Top 3 Correct': '', 'Imaging Findings': '', 'Cited Cases': '', 'Reasoning Score': '', 'Harm': '', 'Comments': ''} for c in valid_cases]).to_excel(writer, sheet_name='Round2', index=False)

# 3. Formatting & Validation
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

print("GENERATED FINAL RE-RUN FILES SUCCESSFULLY.")
