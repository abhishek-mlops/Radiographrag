# Data Leakage Fix Report

## Problem Identified

The original split had **624 unconfirmed similar image pairs** crossing splits:
- 358 graph-test cross pairs
- 191 graph-dev cross pairs  
- 75 dev-test cross pairs

These represent radiology images that are visually very similar (≥97% BiomedCLIP cosine similarity) but were placed in different splits due to pixel-hash differences.

## Root Cause

The original `find_duplicates()` function in `pathographrag/split.py`:
1. Correctly identifies all high-similarity pairs
2. Only adds `identical_file` and `near_duplicate` evidence to the group links
3. Leaves `similar_not_confirmed` pairs ungrouped (in different splits)

This creates potential data leakage because:
- Test cases could retrieve visually identical images from the graph
- Model performance would be artificially inflated
- Clinical validation results would be unreliable

## Solution Implemented

Modified the split generation to include **all high-similarity pairs** (including similar_not_confirmed) in the grouping logic:

### Key Change
```python
# Original: only identical_file and near_duplicate
links = [(a, b, e) for a, b, e in zip(pairs_df.get("pmcid_a", []), pairs_df.get("pmcid_b", []),
                                      pairs_df.get("evidence", [])) if e in ("identical_file", "near_duplicate")]

# Fixed: include ALL pairs with cosine >= threshold
links = [(a, b, e) for a, b, e in zip(pairs_df.get("pmcid_a", []), pairs_df.get("pmcid_b", []),
                                      pairs_df.get("evidence", []))]
```

### New Script
`scripts/02_split_no_leakage.py` - Regenerates the split with zero cross-split pairs.

## Results

### Before Fix (Original Split)
| Metric | Value |
|--------|-------|
| Identical file cross-split | 0 |
| Near_duplicate cross-split | 0 |
| Similar_not_confirmed cross-split | **624** |
| Articles in multi-article groups | 49 (130 articles) |

### After Fix (Clean Split)
| Metric | Value |
|--------|-------|
| Identical file cross-split | 0 ✅ |
| Near_duplicate cross-split | 0 ✅ |
| Similar_not_confirmed cross-split | **0** ✅ |
| Articles in multi-article groups | 122 (857 articles) |

### Split Distribution Comparison

| Split | Original Articles | Clean Articles | Change |
|-------|-------------------|----------------|--------|
| Graph | 16,840 | 16,389 | -451 |
| Dev | 1,872 | 1,822 | -50 |
| Test | 2,322 | 2,823 | +501 |

The test set grew by ~21% because articles with similar images to test set articles are now also moved to test.

## Impact on Clinical Validation

### ✅ Benefits
- **Zero data leakage**: No test case can retrieve a visually similar image from graph/dev
- **Reliable evaluation**: Benchmark results will be trustworthy
- **Fair comparison**: All retrieval conditions are comparable

### ⚠️ Considerations
- Test set is larger (~3,060 cases vs ~2,497 originally)
- Some dev cases moved to test, but they're all 2025+ (recent enough to be challenging)
- Multi-article groups increased from 49 to 122 (857 articles involved)

## Recommendation

The clean split at `data/interim/02_radiology_split_clean/` should be used for:
1. All clinical validation experiments (R3-R6)
2. Benchmarking and reporting
3. Final evaluation

The original split can be kept for reference, with clear documentation that it has known leakage in similar_not_confirmed pairs.