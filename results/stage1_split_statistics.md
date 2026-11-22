# Stage 1: Split Statistics

## Overall Split

- **Seed:** 42
- **Train:** 1960 images (70.0%)
- **Validation:** 420 images (15.0%)
- **Test:** 420 images (15.0%)

## Per-Class Distribution

| Class | Train | Val | Test | Total |
|-------|-------|-----|------|-------|
| bhil | 140 | 30 | 30 | 200 |
| cheriyal | 140 | 30 | 30 | 200 |
| chittara | 140 | 30 | 30 | 200 |
| gond | 140 | 30 | 30 | 200 |
| kalamkari | 140 | 30 | 30 | 200 |
| kalighat | 140 | 30 | 30 | 200 |
| madhubani | 140 | 30 | 30 | 200 |
| pahari | 140 | 30 | 30 | 200 |
| pattachitra | 140 | 30 | 30 | 200 |
| pichwai | 140 | 30 | 30 | 200 |
| santhal | 140 | 30 | 30 | 200 |
| tanjore | 140 | 30 | 30 | 200 |
| thangka | 140 | 30 | 30 | 200 |
| warli | 140 | 30 | 30 | 200 |

## Small-Data Subsets

| Subset | Images per Class | Total Images |
|--------|------------------|--------------|
| 10 per class | 10 | 140 |
| 20 per class | 20 | 280 |
| 50 per class | 50 | 700 |
| Full | 140 | 1960 |

## Normalization

- **Mean:** [0.5954, 0.5193, 0.4649]
- **Std:** [0.3180, 0.3174, 0.3256]
- **Computed from:** 500 training images

## Data Integrity

- **No path overlaps:** ✓
- **No duplicate groups cross splits:** ✓
- **Nested subsets:** ✓

**Status: Stage 1 Complete**