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

stop_terms = ['VDRL', 'TPHA', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3', 'Venereal Disease Research', 'Treponema pallidum hemagglutination assay']
leak_trigger_terms = ['patholog', 'histolog', 'immunohisto', 'FNAC', 'resect', 'therap', 'treated', 'follow-up', 'chemotherap', 'stage', 'nephrectomy', 'laparotomy', 'gastrectomy', 'excision', 'IHC', 'origin', 'clinical diagnosis of', 'diagnosis of', 'diagnosed as', 'was made', 'radiological diagnosis of', 'lobectomy']
diag_terms = ['carcinoma', 'lymphoma', 'suspected', 'non-M3 AML']

current_ids = ['PMC11417161_01', 'PMC11528893_01', 'PMC11577512_01', 'PMC11622799_01', 'PMC11664150_01', 'PMC11688622_01', 'PMC11697483_02', 'PMC11702207_03', 'PMC11705498_01', 'PMC11708202_01', 'PMC11715081_01', 'PMC11718283_01', 'PMC11719029_01', 'PMC11719731_01', 'PMC11720746_01', 'PMC11721699_01', 'PMC11723736_01', 'PMC11723755_01', 'PMC11726622_01', 'PMC11729158_01', 'PMC11729627_01', 'PMC11730055_01', 'PMC11730749_01', 'PMC11730790_01', 'PMC11735731_01', 'PMC11736860_01', 'PMC11737294_01', 'PMC11737886_01', 'PMC11739454_01', 'PMC11741022_01', 'PMC11741090_01', 'PMC11743283_01', 'PMC11745051_01', 'PMC11745220_01', 'PMC11745221_01', 'PMC11745284_01', 'PMC11745971_01', 'PMC11746124_01', 'PMC11747408_01', 'PMC11747477_01', 'PMC11748299_01', 'PMC11748429_01', 'PMC11748440_01', 'PMC11749666_01', 'PMC11749671_01', 'PMC11750786_01', 'PMC11750788_01', 'PMC11750833_01', 'PMC11752142_01', 'PMC11752850_01']

valid_cases = []
last_200_chars_log = []
no_imaging_cases = []

for cid in current_ids:
    d = bench.get(cid)
    if not d: continue
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')
    sentences = d['query']['sentences']

    # Check if case has imaging (CT, MRI, ultrasound, X-ray, PET)
    has_imaging = any(any(img in s['text'].lower() for img in ['ct', 'mri', 'ultrasound', 'usg', 'x-ray', 'radiograph', 'pet']) for s in sentences)
    if not has_imaging:
        no_imaging_cases.append(cid)

    filtered_sents = []
    last_img_idx = -1

    # Find last imaging sentence index
    for idx, s in enumerate(sentences):
        s_lower = s['text'].lower()
        if any(img in s_lower for img in ['ct', 'mri', 'ultrasound', 'usg', 'x-ray', 'radiograph', 'pet']):
            last_img_idx = idx

    # If imaging exists, keep up to last imaging. Otherwise keep up to pathology/surgery boundary
    stop_idx = last_img_idx if last_img_idx != -1 else len(sentences)

    for idx, s in enumerate(sentences):
        if idx > stop_idx: break
        s_text = s['text']
        s_lower = s_text.lower()
        if any(term in s_lower for term in leak_trigger_terms):
            break
        filtered_sents.append(s_text)

    masked_text = ' '.join(filtered_sents)

    # Specific case fixes
    if cid == 'PMC11702207_03':
        masked_text = re.sub(r'culture.*?\.', "", masked_text, flags=re.IGNORECASE)
        masked_text = re.sub(r'organism identification.*?\.', "", masked_text, flags=re.IGNORECASE)
    elif cid == 'PMC11715081_01':
        masked_text = re.sub(r'lobectomy.*?\.', "", masked_text, flags=re.IGNORECASE)
    elif cid == 'PMC11748299_01':
        masked_text = masked_text.replace("diagnosed with AIS", "").replace("testicular feminization syndrome", "")

    # Masking
    mask_list = [gold_diag] + stop_terms + diag_terms
    for term in mask_list:
        if term and len(term) > 2:
            masked_text = re.sub(r'\b' + re.escape(term) + r'\b', '[diagnosis withheld]', masked_text, flags=re.IGNORECASE)

    masked_text = re.sub(r'\bUAT\b', '[diagnosis withheld]', masked_text, flags=re.IGNORECASE)

    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0]) if not ai_rows.empty and 'diagnosis' in ai_rows.columns else 'Not applicable'
    diffs = ai_rows['differential'].dropna().tolist() if not ai_rows.empty and 'differential' in ai_rows.columns else []

    d1 = str(diffs[0]).replace("[", "").replace("]", "").replace("'", "").replace("\n", " ") if len(diffs) > 0 and str(diffs[0]) != '[]' else 'Not applicable'
    d2 = str(diffs[1]).replace("[", "").replace("]", "").replace("'", "").replace("\n", " ") if len(diffs) > 1 and str(diffs[1]) != '[]' else 'Not applicable'
    top3 = f"1. {ai_top}\n2. {d1}\n3. {d2}"

    ai_reason = "Not applicable" # Per rule 4 & instructions for this version
    retrieved = str(ai_rows['past_cases_used'].dropna().iloc[0]) if not ai_rows.empty and 'past_cases_used' in ai_rows.columns else "Not applicable"
    if retrieved == '[]' or not retrieved.strip(): retrieved = "Not applicable"

    valid_cases.append({
        'cid': cid,
        'text': masked_text,
        'top': ai_top,
        'top3': top3,
        'reason': ai_reason,
        'retrieved': retrieved,
        'gold': gold_diag
    })
    last_200_chars_log.append(f"CASE: {cid}\n{masked_text[-200:]}\n" + "-"*50)

# Print cases with no imaging
print("CASES WITH NO IMAGING:", no_imaging_cases)

# Write last 200 chars to text file
with open('last_200_chars.txt', 'w') as f:
    f.write("\n".join(last_200_chars_log))

# Instructions
instructions_r1 = [
    "Step-by-Step Instructions for Round 1:",
    "1. Read the 'Masked case text' for each case carefully. It contains history, symptoms, and imaging findings up to the last pre-definitive imaging.",
    "2. Provide your independent diagnosis in the 'Own Diagnosis' column based strictly on these findings.",
    "3. Keep the 'Reviewer ID' column blank unless explicitly instructed otherwise.",
    "4. Note: Items 4 and 5 (Reasoning and Cited Cases) are not scored in this version."
]

instructions_r2 = [
    "Step-by-Step Instructions for Round 2:",
    "1. Review the masked case text and the AI Outputs ('AI top diagnosis', 'AI top 3', 'AI retrieved cases', 'AI reasoning').",
    "2. Compare the AI outputs against the 'Validated diagnosis'.",
    "3. Select ratings from the drop-down menus in columns I through N:",
    "   - Main Diagnosis: same / related / other",
    "   - Top 3 Correct: yes / no",
    "   - Imaging Findings: correct / partly wrong / invented / not applicable",
    "   - Cited Cases: relevant / partly / misleading / not applicable",
    "   - Reasoning Score: 1-5 or not applicable (1 = no support, 5 = strong support)",
    "   - Harm: none / minor / serious",
    "4. Note: Items 4 and 5 are not scored in this version. Select 'not applicable' where appropriate.",
    "5. Add any free-text remarks in the 'Comments' column."
]

with pd.ExcelWriter('Round1_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': instructions_r1}).to_excel(writer, sheet_name='Instructions', index=False)
    pd.DataFrame([{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'Own Diagnosis': ''} for c in valid_cases]).to_excel(writer, sheet_name='Round1', index=False)

with pd.ExcelWriter('Round2_Doctor_1.xlsx', engine='openpyxl') as writer:
    pd.DataFrame({'Instructions': instructions_r2}).to_excel(writer, sheet_name='Instructions', index=False)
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
        for col, formula in {'I': '"same,related,other"', 'J': '"yes,no"', 'K': '"correct,partly wrong,invented,not applicable"', 'L': '"relevant,partly,misleading,not applicable"', 'M': '"1,2,3,4,5,not applicable"', 'N': '"none,minor,serious"'}.items():
            dv = DataValidation(type="list", formula1=formula, allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}51")
    wb.save(fname)

print("COMPLETED ALL FINAL FIXES SUCCESSFULLY.")
