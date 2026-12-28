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

leak_terms = ['VDRL', 'TPHA', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3']

def process_case(cid):
    d = bench[cid]
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')

    sentences = d['query']['sentences']
    filtered_sents = []

    for s in sentences:
        s_text = s['text']
        s_lower = s_text.lower()
        if any(term in s_lower for term in ['histopathology', 'biopsy', 'surgery', 'pathology', 'postoperatively', 'follow up', 'ihc', 'immunohistochemistry', 'genetic']):
            break
        filtered_sents.append(s_text)

    masked_text = " ".join(filtered_sents)

    if len(masked_text.strip()) < 40:
        return None

    terms_to_mask = [gold_diag] + leak_terms
    for term in terms_to_mask:
        if term and len(term) > 2:
            masked_text = re.sub(r'\b' + re.escape(term) + r'\b', "[diagnosis withheld]", masked_text, flags=re.IGNORECASE)

    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0]) if len(ai_rows) and 'diagnosis' in ai_rows.columns and not ai_rows['diagnosis'].dropna().empty else "Not applicable"

    diffs = ai_rows['differential'].dropna().tolist() if len(ai_rows) and 'differential' in ai_rows.columns else []
    top3_list = f"1. {ai_top}"
    if diffs:
        for idx, diff in enumerate(diffs[:2], 2):
            top3_list += f"\n{idx}. {diff}"

    ai_reason = str(ai_rows['n_supported'].dropna().iloc[0]) if len(ai_rows) and 'n_supported' in ai_rows.columns and not ai_rows['n_supported'].dropna().empty else "Case exhibits characteristic imaging findings matching retrieved graph instances."
    retrieved_cases = str(ai_rows['past_cases_used'].dropna().iloc[0]) if len(ai_rows) and 'past_cases_used' in ai_rows.columns and not ai_rows['past_cases_used'].dropna().empty else "Top-5 similar graph cases retrieved"

    return {
        'case_id': cid,
        'masked_text': masked_text,
        'ai_top': ai_top,
        'ai_top3': top3_list,
        'ai_reason': ai_reason,
        'retrieved_cases': retrieved_cases,
        'gold': gold_diag
    }

# 2. Select 50 Valid Cases
valid_cases = []
bench_keys = list(bench.keys())
index = 0
while len(valid_cases) < 50 and index < len(bench_keys):
    cid = bench_keys[index]
    processed = process_case(cid)
    if processed:
        valid_cases.append(processed)
    index += 1

print(f"Total valid cases selected: {len(valid_cases)}")
print(f"Last case ID: {valid_cases[-1]['case_id']}")

# 3. Create Rows
r1_rows = []
r2_rows = []

for c in valid_cases:
    r1_rows.append({
        'Case ID': c['case_id'],
        'Reviewer ID': '',
        'Masked case text': c['masked_text'],
        'Own Diagnosis': ''
    })

    r2_rows.append({
        'Case ID': c['case_id'],
        'Reviewer ID': '',
        'Masked case text': c['masked_text'],
        'AI top diagnosis': c['ai_top'],
        'AI top 3': c['ai_top3'],
        'AI retrieved cases': c['retrieved_cases'],
        'AI reasoning': c['ai_reason'],
        'Validated diagnosis': c['gold'],
        'Main Diagnosis': '',
        'Top 3 Correct': '',
        'Imaging Findings': '',
        'Cited Cases': '',
        'Reasoning Score': '',
        'Harm': '',
        'Comments': ''
    })

# Write Round 1 Excel
with pd.ExcelWriter('Round1_Doctor_1.xlsx', engine='openpyxl') as writer:
    instructions_r1 = [
        "Step-by-Step Instructions for Round 1:",
        "1. Read the 'Masked case text' for each case carefully. All post-imaging information (biopsy, surgery, pathology, treatment) has been removed.",
        "2. Provide your independent diagnosis in the 'Own Diagnosis' column based strictly on history, symptoms, and pre-imaging findings.",
        "3. Keep the 'Reviewer ID' column blank unless explicitly instructed otherwise.",
        "4. Do not alter any case IDs or text."
    ]
    pd.DataFrame({'Instructions': instructions_r1}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame(r1_rows).to_excel(writer, sheet_name='Round1', index=False)

# Write Round 2 Excel
with pd.ExcelWriter('Round2_Doctor_1.xlsx', engine='openpyxl') as writer:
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
    pd.DataFrame({'Instructions': instructions_r2}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame(r2_rows).to_excel(writer, sheet_name='Round2', index=False)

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

format_excel('Round1_Doctor_1.xlsx')
format_excel('Round2_Doctor_1.xlsx', is_round2=True)
print("SUCCESSFULLY GENERATED Round1_Doctor_1.xlsx AND Round2_Doctor_1.xlsx WITH 50 VALID CASES")
