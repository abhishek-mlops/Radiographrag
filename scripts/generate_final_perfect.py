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

STOP_TERMS = ['VDRL', 'TPHA', 'anti-PLA2R', 'PLA2R', 'pSPN', 'UAT', 'N. farcinica', 'Denosumab', 'H3.3', 'Venereal Disease Research', 'Treponema pallidum hemagglutination assay', 'R-CHOP']
LEAK_TRIGGER_TERMS = ['histopathology', 'biopsy', 'surgery', 'pathology', 'postoperatively', 'follow up', 'ihc', 'immunohistochemistry', 'genetic', 'stain', 'microscopic', 'diagnosis of', 'diagnosed as', 'was made', 'nephrectomy', 'laparotomy', 'gastrectomy', 'excision', 'lobectomy', 'culture', 'organism identification', 'testicular feminization syndrome', 'diagnosed with AIS']
IMAGING_TERMS = ['ct', 'mri', 'ultrasound', 'usg', 'x-ray', 'radiograph', 'pet', 'fluoroscopy']
DROP_LIST = ['PMC11715081_01', 'PMC11705498_01', 'PMC11749671_01', 'PMC11748307_01', 'PMC11745285_01', 'PMC11683255_01', 'PMC11742370_01', 'PMC11706713_01', 'PMC11664618_01', 'PMC11573806_01', 'PMC11702207_03']

def clean_diff(val):
    if val is None: return []
    try:
        if pd.isna(val): return []
    except (TypeError, ValueError):
        pass
    if isinstance(val, (list, tuple)):
        items = [str(x).strip() for x in val]
    else:
        s = str(val).replace('[', '').replace(']', '').replace("'", "").replace('"', '')
        # Split strictly by comma or semicolon to prevent merging multiple diagnoses onto one line
        items = [x.strip() for x in re.split(',|;', s) if x.strip()]
    return [i for i in items if i and i.lower() != 'not applicable']

def process_case(cid, d):
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')
    sentences = d['query']['sentences']

    img_indices = [i for i, s in enumerate(sentences) if any(term in s['text'].lower() for term in IMAGING_TERMS)]
    if not img_indices: return None

    last_img_idx = img_indices[-1]
    filtered_sents = []
    for idx, s in enumerate(sentences):
        if idx > last_img_idx: break
        if any(term in s['text'].lower() for term in LEAK_TRIGGER_TERMS): break
        filtered_sents.append(s['text'])

    text = ' '.join(filtered_sents)
    if len(text.strip()) < 300: return None
    if not any(term in text.lower() for term in IMAGING_TERMS): return None

    # Append Image Findings summary from benchmark query image captions if available
    query_images = d['query'].get('images', [])
    if query_images:
        captions = [im.get('caption', '') for im in query_images if im.get('caption')]
        if captions:
            text += "\n\nImaging Findings (Image Captions):\n" + "\n".join(f"- {cap}" for cap in captions)

    mask_list = [gold_diag] + STOP_TERMS
    for term in mask_list:
        if term and len(term) > 2:
            text = re.sub(r'\b' + re.escape(term) + r'\b', '[diagnosis withheld]', text, flags=re.IGNORECASE)

    text = text.replace("Venereal Disease Research", "[diagnosis withheld]")

    ai_rows = answers_df[answers_df['case_id'] == cid]
    if ai_rows.empty: return None

    ai_top = str(ai_rows['diagnosis'].dropna().iloc[0])
    diffs = clean_diff(ai_rows['differential'].dropna().iloc[0] if 'differential' in ai_rows.columns else "")

    # Ensure exactly 3 lines with 1 diagnosis per line
    d1 = diffs[0] if len(diffs) > 0 else 'Not applicable'
    d2 = diffs[1] if len(diffs) > 1 else 'Not applicable'
    top3 = f"1. {ai_top}\n2. {d1}\n3. {d2}"

    return {'cid': cid, 'text': text, 'top': ai_top, 'top3': top3, 'gold': gold_diag}

final_50 = []
for cid, d in bench.items():
    if cid in DROP_LIST: continue
    res = process_case(cid, d)
    if res:
        final_50.append(res)
    if len(final_50) == 50: break

r1_data = [{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'Own Diagnosis': ''} for c in final_50]
r2_data = [{'Case ID': c['cid'], 'Reviewer ID': '', 'Masked case text': c['text'], 'AI top diagnosis': c['top'], 'AI top 3': c['top3'],
            'AI retrieved cases': 'Not applicable', 'AI reasoning': 'Not applicable', 'Validated diagnosis': c['gold'],
            'Main Diagnosis': '', 'Top 3 Correct': '', 'Imaging Findings': '', 'Cited Cases': '', 'Reasoning Score': '', 'Harm': '', 'Comments': ''} for c in final_50]

for fname, data, sheet in [('Round1_Doctor_1.xlsx', r1_data, 'Round1'), ('Round2_Doctor_1.xlsx', r2_data, 'Round2')]:
    with pd.ExcelWriter(fname, engine='openpyxl') as writer:
        instr = ["1. Read masked text (pre-imaging findings + image captions included).", "2. Item 4 and 5 are not scored in this version.", "3. Enter diagnosis (R1) or ratings (R2)."]
        pd.DataFrame({'Instructions': instr}).to_excel(writer, sheet_name='Instructions', index=False)
        pd.DataFrame(data).to_excel(writer, sheet_name=sheet, index=False)

    wb = openpyxl.load_workbook(fname)
    ws = wb[sheet]
    for row in ws.iter_rows():
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical='top')
    ws.freeze_panes = 'A2'
    for i in range(1, ws.max_column + 1): ws.column_dimensions[get_column_letter(i)].width = 30
    if sheet == 'Round2':
        # Add comprehensive dropdown options including 'not applicable'
        validations = {
            'I': '"same,related,other"',
            'J': '"yes,no"',
            'K': '"correct,partly wrong,invented,not applicable"',
            'L': '"relevant,partly,misleading,not applicable"',
            'M': '"1,2,3,4,5,not applicable"',
            'N': '"none,minor,serious,not applicable"'
        }
        for col, formula in validations.items():
            dv = DataValidation(type="list", formula1=formula, allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}51")
    wb.save(fname)

print("SUCCESS: RE-GENERATED FILES WITH STREAMS FOR IMAGING CAPTIONS, STRICT TOP-3 FORMATTING, AND FULL DROPDOWNS.")
