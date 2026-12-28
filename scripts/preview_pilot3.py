import json, re, pandas as pd

pilot_ids = ['PMC3529871_01', 'PMC8645497_01', 'PMC6794605_01']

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
    print(cid)
    print("gold:", d.get('gold', {}).get('final_diagnosis'))
    print("has_images:", meta.loc[cid, 'has_radiology_images'] if cid in meta.index else 'NA',
          "n_images:", meta.loc[cid, 'n_images'] if cid in meta.index else 'NA')
    print("n_sentences:", len(d['query']['sentences']))
    for s in d['query']['sentences']:
        print(f"  S{s['sent_id']}: {s['text'][:200]}")
    print("IMAGES:")
    for im in d['query'].get('images', []):
        print("   -", im.get('file'), "|caption:", im.get('caption'), "|kind:", im.get('image_kind'), "|stain:", im.get('stain_primary'))
