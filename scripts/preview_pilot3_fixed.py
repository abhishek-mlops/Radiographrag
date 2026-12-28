import json, re, pandas as pd

# Use IDs present in benchmark
pilot_ids = ['PMC9194585_01', 'PMC8645497_01', 'PMC6794605_01']

bench = {}
for f in ['data/benchmark_v1/benchmark_test.jsonl', 'data/benchmark_v1/benchmark_dev.jsonl']:
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get('case_id') in pilot_ids:
                bench[d['case_id']] = d

meta = pd.read_parquet('data/interim/01_radiology/radiology_cases.parquet').set_index('case_id')

for cid in pilot_ids:
    d = bench.get(cid)
    if d is None:
        print(f"{cid}: NOT IN BENCHMARK")
        continue
    print("=" * 70)
    print(f"CASE ID: {cid}")
    print("GOLD DIAGNOSIS:", d.get('gold', {}).get('final_diagnosis'))

    # Process text (filter sentences)
    sentences = d['query']['sentences']
    filtered_sents = []
    for s in sentences:
        s_text = s['text'].lower()
        if any(term in s_text for term in ['histopathology', 'biopsy', 'surgery', 'pathology', 'postoperatively']):
            break
        filtered_sents.append(s['text'])

    text = " ".join(filtered_sents)

    # Masking
    gold_diag = d.get('gold', {}).get('final_diagnosis', '')
    if gold_diag:
        for term in gold_diag.split(' '):
            if len(term) > 3 and term.lower() not in ['with', 'and', 'the']:
                text = re.sub(re.escape(term), "[diagnosis withheld]", text, flags=re.IGNORECASE)

    print("PROCESSED TEXT SNIPPET:", text[:600] + "...")

    print("IMAGES:")
    for im in d['query'].get('images', []):
        print("   -", im.get('file'), "| Caption:", im.get('caption'), "| Kind:", im.get('image_kind'))
