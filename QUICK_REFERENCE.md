# Quick Reference Guide

Fast access to common commands and information.

---

## 🔍 Check Status

```bash
# Current baseline progress
python check_progress.py

# Monitor continuously (5 min intervals)
python monitor_continuous.py

# Monitor periodically (30 min intervals)
python monitor_periodic.py

# View latest log entries
Get-Content baselines_log.txt -Tail 20

# Check Python processes
Get-Process python
```

---

## 🚀 Quick Starts

### Stage 4: Analyze Baselines (when complete)
```bash
python analyze_stage4.py
```

### Stage 6: RL Search
```bash
# Quick test (30 min)
python quick_rl_test.py

# Full search (10-15 hrs)
python run_stage6.py --subset 10pc --iterations 100

# Custom configuration
python run_stage6.py --subset 10pc --iterations 50 --policies 4
```

### Stage 7: Random Search
```bash
# Full search (10-15 hrs)
python run_stage7.py --subset 10pc --num-policies 800

# Quick test
python run_stage7.py --subset 10pc --num-policies 100
```

### Complete Pipeline
```bash
# Launch full pipeline (wait for baselines first)
python launch_full_pipeline.py --wait-for-baselines

# Start from specific stage
python launch_full_pipeline.py --start-from stage6

# Just check if baselines are done
python launch_full_pipeline.py --check-baselines
```

---

## 📊 View Results

### Baselines
```powershell
# View CSV
Import-Csv results\baselines.csv | Format-Table

# Count completed
(Import-Csv results\baselines.csv).Count

# Best results
Import-Csv results\baselines.csv | Sort-Object final_val_f1 -Descending | Select-Object -First 5
```

### RL Search
```bash
# View summary
cat results/rl_search_full_10pc/summary.json

# View config
cat results/rl_search_full_10pc/config.json

# List checkpoints
ls results/rl_search_full_10pc/checkpoint_*.pt
```

### Random Search
```bash
# View summary
cat results/random_search_full_10pc/summary.json
```

---

## 🛠️ Useful Commands

### Kill Running Experiments (if needed)
```powershell
Get-Process python | Stop-Process
```

### Restart Baselines (if needed)
```bash
cd experiments
python baselines.py
```

### Clean Results (CAUTION!)
```powershell
# Backup first!
Copy-Item results results_backup -Recurse

# Remove specific results
Remove-Item results/baselines.csv
Remove-Item results/rl_search_* -Recurse
```

---

## 📈 Expected Results Summary

### Stage 4: Baselines
- **Files:** `results/baselines.csv`, `results/stage4_baselines_report.md`
- **Plots:** `results/figures/baselines_*.png`
- **Expected:** 6 strategies, 4 sizes, 3 seeds = 72 experiments

### Stage 6: RL Search
- **Files:** `results/rl_search_full_10pc/summary.json`
- **Best F1:** Expected 0.35-0.45 (target)
- **Time:** ~10-15 hours (100 iterations)

### Stage 7: Random Search
- **Files:** `results/random_search_full_10pc/summary.json`
- **Best F1:** Expected 0.30-0.40
- **Time:** ~10-15 hours (800 policies)

---

## ⚡ Time Estimates (CPU)

| Stage | Task | Time |
|-------|------|------|
| 4 | Baselines (72 exp) | 6-8 hrs |
| 4 | Analysis | 5 min |
| 6 | RL Search (100 iter) | 10-15 hrs |
| 7 | Random Search (800) | 10-15 hrs |
| - | Comparison | 5 min |
| 8 | Final Training | 2-4 hrs |
| 9 | Data Efficiency | 3-5 hrs |
| 10 | Ablations | 3-5 hrs |
| 11 | Analysis | 30 min |
| 12 | Final Report | 5 min |
| **Total** | **Full Pipeline** | **40-60 hrs** |

---

## 🎯 Key Metrics to Watch

### Baselines
- **none @ full:** Target 0.50-0.60 (achieved: 0.54-0.58 ✓)
- **Best baseline:** Target 0.30-0.40
- **Data scaling:** 10% → 100% improvement

### RL Search
- **Convergence:** Reward should increase over iterations
- **Best policy:** Should beat best baseline by 10-20%
- **vs Random:** RL should outperform random search

### Final Results
- **Test F1:** Target 0.45-0.55 (full model)
- **Improvement:** RL policy vs no augmentation
- **Generalization:** Val vs Test performance gap

---

## 🔧 Troubleshooting

### Baselines stuck at 6/72?
```bash
# Results save every 6 experiments
# Check log for actual progress
Get-Content baselines_log.txt -Tail 10
```

### Out of memory?
```bash
# Reduce batch size in scripts (line ~130-140)
# batch_size=32  # instead of 64
```

### RL search taking too long?
```bash
# Reduce iterations or policies per iteration
python run_stage6.py --iterations 50 --policies 4
```

### Need to resume?
```bash
# Check last checkpoint
ls results/rl_search_full_10pc/checkpoint_*.pt

# Checkpoints saved every 10 iterations
# Manual resume not yet implemented
```

---

## 📝 File Locations

```
Important Files:
├── results/baselines.csv              # Stage 4 results
├── results/stage4_baselines_report.md # Stage 4 analysis
├── results/rl_search_full_10pc/       # Stage 6 results
├── results/random_search_full_10pc/   # Stage 7 results
├── results/comparison/                # RL vs Random plots
├── results/data_efficiency/           # Stage 9 results
├── results/ablations/                 # Stage 10 results
├── results/analysis/                  # Stage 11 outputs
└── results/FINAL_REPORT.md            # Stage 12 report
```

---

## 🎓 Documentation

- **README.md** - Project overview
- **PROJECT_STATUS.md** - Detailed status
- **EXECUTION_GUIDE.md** - Step-by-step instructions
- **COMPLETION_SUMMARY.md** - Implementation summary
- **ALL_STAGES_COMPLETE.md** - Complete overview
- **QUICK_REFERENCE.md** - This file

---

## 💡 Pro Tips

1. **Run overnight:** Stages 6-7 take 10-15 hours each
2. **Monitor remotely:** Use `monitor_periodic.py` (30 min checks)
3. **Parallel execution:** Run RL and Random search simultaneously
4. **Save checkpoints:** Results auto-save, but backup periodically
5. **GPU speedup:** 3-5× faster if GPU available

---

## 🆘 Quick Help

```bash
# Any script help
python <script_name>.py --help

# Example:
python run_stage6.py --help
python run_stage7.py --help
python run_stage10.py --help
```

---

*Last updated: After full implementation completion*
