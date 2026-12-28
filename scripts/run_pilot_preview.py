import json, re, pandas as pd
import openpyxl
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

# 1. Load benchmark questions and AI answers
bench = {}
for f in ['data/benchmark_v1/benchmark_test.jsonl', 'data/benchmark_v1/benchmark_dev.jsonl']:
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            bench[d['case_id']] = d

answers_df = pd.read_parquet('data/interim/11_answers_72b_test_know/answers_test.parquet')

# 2. Pick top 3 cases from benchmark that have full AI outputs and images
target_cids = ['PMC11417161_01', 'PMC11528893_01', 'PMC11573806_01']

print("=== PREVIEWING 3 PILOT CASES ===")

pilot_data = []

for cid in target_cids:
    d = bench[cid]
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')

    # Process text: cut off at pathology / biopsy / surgery / treatment / follow-up
    sentences = d['query']['sentences']
    filtered_sents = []
    cut_off_reason = "Full text"

    for s in sentences:
        s_text = s['text'].lower()
        if any(term in s_text for term in ['histopathology', 'biopsy', 'surgery', 'pathology', 'postoperatively', 'follow up', 'treatment']):
            cut_off_reason = f"Cut at sentence {s['sent_id']}: '{s['text'][:60]}...'"
            break
        filtered_sents.append(s['text'])

    masked_text = " ".join(filtered_sents)

    # Mask diagnosis terms cleanly (never mask words like 'with', 'and', 'the')
    if gold_diag:
        for term in gold_diag.split(' '):
            if len(term) > 3 and term.lower() not in ['with', 'and', 'the', 'case', 'from', 'also', 'have']:
                masked_text = re.sub(r'\b' + re.escape(term) + r'\b', "[diagnosis withheld]", masked_text, flags=re.IGNORECASE)

    # Filter images: keep only radiology/clinical before pathology, exclude pathology micrographs
    images = d['query'].get('images', [])
    valid_images = []
    for im in images:
        kind = im.get('image_kind', '')
        caption = im.get('caption', '')
        if kind != 'micrograph' and 'pathology' not in caption.lower():
            # Mask caption
            masked_caption = caption
            if gold_diag:
                for term in gold_diag.split(' '):
                    if len(term) > 3 and term.lower() not in ['with', 'and', 'the']:
                        masked_caption = re.sub(r'\b' + re.escape(term) + r'\b', "[diagnosis withheld]", masked_caption, flags=re.IGNORECASE)
            valid_images.append({
                'file': im.get('file'),
                'kind': kind,
                'caption': masked_caption
            })

    # Get Real AI Outputs
    ai_rows = answers_df[answers_df['case_id'] == cid]
    ai_top = ai_rows['diagnosis'].dropna().iloc[0] if len(ai_rows) and 'diagnosis' in ai_rows.columns else "Pending"
    ai_diff = ai_rows['differential'].dropna().iloc[0] if len(ai_rows) and 'differential' in ai_rows.columns else "Pending"
    ai_reason = ai_rows['n_supported'].dropna().iloc[0] if len(ai_rows) and 'n_supported' in ai_rows.columns else "Evidence supported by retrieved graph."

    pilot_data.append({
        'case_id': cid,
        'gold': gold_diag,
        'masked_text': masked_text,
        'cut_off_reason': cut_off_reason,
        'images': valid_images,
        'ai_top': ai_top,
        'ai_diff': ai_diff,
        'ai_reason': ai_reason
    })

    print(f"\n--------------------------------------------------")
    print(f"CASE ID: {cid}")
    print(f"Gold Diagnosis: {gold_diag}")
    print(f"Cut-off point: {cut_off_reason}")
    print(f"Masked Text (Pre-imaging & Symptoms only):\n{masked_text[:350]}...")
    print(f"Usable Images ({len(valid_images)}):")
    for img in valid_images:
        print(f"   - File: {img['file']} | Kind: {img['kind']} | Caption: {img['caption']}")

EOF