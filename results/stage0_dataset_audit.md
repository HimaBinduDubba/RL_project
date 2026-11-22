# Stage 0: Dataset Audit Report

## Summary

- **Classes:** 14
- **Total Images:** 2800
- **Valid Images:** 2800
- **Corrupt Files:** 0

## Classes and Counts

| # | Class | Count |
|---|-------|-------|
| 1 | bhil | 200 |
| 2 | cheriyal | 200 |
| 3 | chittara | 200 |
| 4 | gond | 200 |
| 5 | kalamkari | 200 |
| 6 | kalighat | 200 |
| 7 | madhubani | 200 |
| 8 | pahari | 200 |
| 9 | pattachitra | 200 |
| 10 | pichwai | 200 |
| 11 | santhal | 200 |
| 12 | tanjore | 200 |
| 13 | thangka | 200 |
| 14 | warli | 200 |

## Image Properties

**Formats:** {'JPEG': np.int64(2702), 'PNG': np.int64(83), 'WEBP': np.int64(8), 'GIF': np.int64(7)}

**Color Modes:** {'RGB': np.int64(2730), 'RGBA': np.int64(48), 'P': np.int64(19), 'L': np.int64(2), 'LA': np.int64(1)}

**Dimensions:**
- Width: 61-7761 (mean: 791.7)
- Height: 64-5489 (mean: 847.4)

## Duplicates

- **Exact duplicates:** 54 groups
- **Near-duplicates:** 142 groups, 299 total files

## Next Steps

1. Clean and deduplicate dataset
2. Create stratified 70/15/15 splits (seed 42)
3. Create small-data subsets (10, 20, 50 per class)
4. Compute normalization statistics

## Acceptance Criteria

- ✓ All 2800 images inspected
- ✓ 14 classes confirmed
- ✓ Duplicates detected and grouped
- ✓ Visualizations generated

**Status: Stage 0 Complete - Awaiting confirmation to proceed to Stage 1**