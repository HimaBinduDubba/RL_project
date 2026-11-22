# Complete Execution Guide

Step-by-step guide to execute the full 12-stage pipeline.

---

## Quick Status Check

```bash
python check_progress.py
```

---

## Stage-by-Stage Execution

### ✅ Stages 0-3: COMPLETE
These stages have already been successfully completed:
- Stage 0: Dataset audit
- Stage 1: Data splitting
- Stage 2: Augmentation engine
- Stage 3: Models & training pipeline

---

### ⏳ Stage 4: Baseline Experiments (IN PROGRESS)

**Status:** 6/72 experiments complete (8.3%)  
**Estimated time remaining:** ~4-5 hours

**Monitor progress:**
```bash
python check_progress.py
```

**When complete, analyze results:**
```bash
python analyze_stage4.py
```

**Outputs:**
- `results/baselines.csv` - Raw results
- `results/stage4_baselines_report.md` - Analysis report
- `results/figures/baselines_*.png` - Comparison plots

---

### Stage 5: RL Controller ✅ COMPLETE

Implementation and testing complete. Ready for Stage 6.

---

### Stage 6: RL-Driven Policy Search

**Time estimate:** 10-15 hours (100 iterations)

**Quick test (30 minutes):**
```bash
python quick_rl_test.py
```

**Full search options:**

**Option A: Fast (10% data, good for development)**
```bash
python run_stage6.py --subset 10pc --iterations 100 --policies 8
```

**Option B: Accurate (full data, best results)**
```bash
python run_stage6.py --subset full --iterations 100 --policies 8
```

**Option C: Quick run (fewer iterations)**
```bash
python run_stage6.py --subset 10pc --iterations 50 --policies 4
```

**Outputs:**
- `results/rl_search_full_10pc/`
  - `config.json` - Configuration
  - `history_final.json` - Complete search history
  - `checkpoint_*.pt` - Model checkpoints (every 10 iterations)
  - `summary.json` - Final summary with best policy

**Monitor progress:**
```bash
# View last checkpoint
ls results/rl_search_full_10pc/checkpoint_*.pt

# Check summary (after completion)
cat results/rl_search_full_10pc/summary.json
```

---

### Stage 7: Random Search Control

**Time estimate:** 10-15 hours (800 policies)

Run random search as a control to compare against RL:

```bash
# Same number of evaluations as RL search (100 iter × 8 policies = 800)
python run_stage7.py --subset 10pc --num-policies 800
```

**Quick test:**
```bash
python run_stage7.py --subset 10pc --num-policies 50
```

**Outputs:**
- `results/random_search_full_10pc/`
  - `summary.json` - Statistics (mean, std, best)
  - `checkpoint_*.json` - Progress checkpoints

---

### Compare RL vs Random Search

After both Stage 6 and 7 complete:

```bash
python compare_search_methods.py
```

**Outputs:**
- `results/comparison/`
  - `best_f1_comparison.png` - Bar chart comparison
  - `search_progress.png` - RL learning curve vs random baseline
  - `reward_distributions.png` - Distribution histograms

---

### Stage 8: Final Training with Best Policy

**Time estimate:** 2-4 hours (200 epochs, ResNet-18)

After RL search completes:

```bash
# With ResNet-18 (recommended)
python run_stage8.py --model resnet18 --epochs 200 --search-dir results/rl_search_full_10pc

# With ProxyCNN (faster)
python run_stage8.py --model proxycnn --epochs 200 --search-dir results/rl_search_full_10pc
```

**Manual policy specification (if needed):**
```bash
# Edit run_stage8.py to add your policy, then:
python run_stage8.py --model resnet18 --epochs 200 --manual-policy
```

**Outputs:**
- `results/final_training/`
  - `final_results.json` - Test set performance
  - `final_model.pt` - Trained model weights

---

### Stage 9: Data Efficiency Study

**Time estimate:** 3-5 hours (4 sizes × 2 policies × 3 seeds = 24 experiments)

Evaluate how policies perform across different data sizes:

```bash
# Using best policy from RL search
python run_stage9.py --search-dir results/rl_search_full_10pc --seeds 3

# Or with manual policy
python run_stage9.py --manual-policy --seeds 3
```

**Outputs:**
- `results/data_efficiency/`
  - `data_efficiency_results.csv` - Raw results
  - `data_efficiency.png` - Learning curves plot

---

### Stage 10: Ablation Studies

**Not yet implemented.** Will include:
- Full search space vs art-safe search space
- Number of sub-policies (3, 5, 7)
- Operations per sub-policy (1, 2, 3)
- Effect of specific operation types

---

### Stage 11: Analysis & Visualization

**Not yet implemented.** Will include:
- Policy composition analysis (which ops are most common?)
- Magnitude distribution analysis
- Correlation between policy structure and performance
- Visualization of discovered policies applied to sample images

---

### Stage 12: Final Documentation & Report

**Not yet implemented.** Will include:
- Comprehensive results report
- Best practices and recommendations
- Lessons learned
- Future work suggestions

---

## Recommended Execution Order

### Option 1: Complete Sequential Execution
```bash
# Wait for Stage 4 to complete
python check_progress.py

# Analyze Stage 4
python analyze_stage4.py

# Run RL search
python run_stage6.py --subset 10pc --iterations 100

# Run random search (parallel or sequential)
python run_stage7.py --subset 10pc --num-policies 800

# Compare methods
python compare_search_methods.py

# Final training
python run_stage8.py --model resnet18 --epochs 200

# Data efficiency
python run_stage9.py --seeds 3
```

### Option 2: Quick Validation Path
```bash
# Quick RL test
python quick_rl_test.py

# If successful, run smaller experiments
python run_stage6.py --subset 10pc --iterations 20
python run_stage7.py --subset 10pc --num-policies 160
python compare_search_methods.py
python run_stage9.py --manual-policy --seeds 1
```

### Option 3: Parallel Execution
```bash
# Terminal 1: Stage 4 baselines (already running)
python check_progress.py

# Terminal 2: Start RL search now (doesn't need baselines)
python run_stage6.py --subset 10pc --iterations 100

# Terminal 3: Start random search
python run_stage7.py --subset 10pc --num-policies 800

# After all complete, compare and continue
```

---

## Computational Requirements

### Time Estimates (CPU)
| Stage | Quick Test | Full Run |
|-------|-----------|----------|
| 4: Baselines | N/A | 6-8 hrs |
| 5: RL Controller | ✓ Complete | ✓ Complete |
| 6: RL Search | 30 min | 10-15 hrs |
| 7: Random Search | 1 hr | 10-15 hrs |
| 8: Final Training | 1 hr | 2-4 hrs |
| 9: Data Efficiency | 1 hr | 3-5 hrs |
| **Total** | **~4 hrs** | **~40-50 hrs** |

### With GPU (estimated speedup)
- 3-5× faster for training
- Total time: ~10-15 hours for full pipeline

### Storage Requirements
- Raw data: ~500 MB
- Results & checkpoints: ~1-2 GB
- Models: ~100-500 MB
- **Total:** ~2-3 GB

---

## Troubleshooting

### Stage 4 stuck or taking too long?
```bash
# Check if Python process is running
Get-Process python

# Kill if needed and restart
Get-Process python | Stop-Process
python experiments/baselines.py
```

### RL search out of memory?
```bash
# Reduce batch size in run_stage6.py (line ~135):
# batch_size=32  # Instead of 64

# Or reduce policies per iteration:
python run_stage6.py --policies 4  # Instead of 8
```

### Need to resume interrupted search?
```bash
# RL search saves checkpoints automatically
# Check latest checkpoint:
ls results/rl_search_full_10pc/checkpoint_*.pt

# Resume is not yet implemented, but you can:
# 1. Check how many iterations completed
# 2. Run remaining iterations separately
```

---

## Expected Results

Based on similar studies (AutoAugment, RandAugment):

### Validation F1 Scores (10% data)
- **No augmentation:** 0.17-0.19
- **Standard augmentation:** 0.25-0.30
- **Baseline methods:** 0.28-0.35
- **RL-discovered policy:** 0.35-0.45 (target)

### Key Questions to Answer
1. Does RL search outperform random search?
2. Which augmentation operations are most effective?
3. How much data is needed for the policy to help?
4. Are art-specific policies better than generic ones?

---

## Output Files Summary

```
results/
├── baselines.csv                          # Stage 4 results
├── stage4_baselines_report.md            # Stage 4 analysis
├── rl_search_full_10pc/                  # Stage 6 RL search
│   ├── config.json
│   ├── history_final.json
│   ├── checkpoint_*.pt
│   └── summary.json
├── random_search_full_10pc/              # Stage 7 random search
│   ├── summary.json
│   └── checkpoint_*.json
├── comparison/                            # RL vs Random comparison
│   ├── best_f1_comparison.png
│   ├── search_progress.png
│   └── reward_distributions.png
├── final_training/                        # Stage 8 final model
│   ├── final_results.json
│   └── final_model.pt
├── data_efficiency/                       # Stage 9 data study
│   ├── data_efficiency_results.csv
│   └── data_efficiency.png
└── figures/                               # Various plots
    └── *.png
```

---

## Support & Documentation

- **Status:** `PROJECT_STATUS.md` - Current progress
- **Overview:** `README.md` - Project documentation
- **This file:** `EXECUTION_GUIDE.md` - How to run everything

---

*Last updated: Stage 5 complete, Stages 6-9 scripts ready*
