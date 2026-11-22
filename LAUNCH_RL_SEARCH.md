# Launch RL Search - Step by Step Guide

## 🎯 Current Status: READY TO LAUNCH!

✅ **72 baseline experiments** complete
✅ **Interactive dashboard** running at http://localhost:8502
✅ **All components** tested and working
✅ **Target to beat**: F1 = 0.5756

---

## 🚀 Option 1: Quick Test First (RECOMMENDED)

### Step 1: Run Quick Test (10 minutes)

```bash
python run_stage6.py --subset 10pc --iterations 5
```

**What this does:**
- Runs 5 RL iterations (very fast, validates everything works)
- Uses 10% of data (140 training images)
- Each iteration: generates 10 policies, evaluates them, updates controller
- Total: ~50 policy evaluations

**Expected time:** 5-10 minutes

**Output files:**
- `results/stage6_rl_search_10pc_5iter.json` - All results
- `results/stage6_rl_search_10pc.log` - Detailed log
- `results/stage6_best_policy.json` - Best policy found

---

### Step 2: Monitor Progress

While it runs, open another terminal and watch the log:

```bash
# PowerShell
Get-Content results\stage6_rl_search_10pc.log -Wait -Tail 20

# Or use tail command if available
tail -f results/stage6_rl_search_10pc.log
```

You'll see:
```
Iteration 1/5
  Generating 10 policies...
  Evaluating policy 1/10... F1=0.1823
  Evaluating policy 2/10... F1=0.1956
  ...
  Best policy this iteration: F1=0.2145
  Updating controller...
  
Iteration 2/5
  ...
```

---

### Step 3: Check Results

```bash
python -c "import json; r=json.load(open('results/stage6_rl_search_10pc_5iter.json')); print(f'Best F1: {r[\"best_policy\"][\"reward\"]:.4f}')"
```

**If best F1 > 0.17:** Success! The system works.
**If best F1 < 0.15:** May need to debug, but try full search anyway.

---

## 🔥 Option 2: Full RL Search (2 hours)

### Step 1: Launch Full Search

```bash
python run_stage6.py --subset 10pc --iterations 100
```

**What this does:**
- Runs 100 RL iterations
- Uses 10% of data (140 training images)
- Each iteration: 10 policies evaluated
- Total: ~1000 policy evaluations
- Controller learns optimal augmentation patterns

**Expected time:** ~2 hours (600s per iteration × 100)

**Why 10pc?**
- Faster evaluation (17s/epoch vs 60s/epoch on full data)
- Still representative of performance
- Best policy can be validated on full data later (Stage 8)

---

### Step 2: Monitor Real-Time

**Terminal 1** (running search):
```bash
python run_stage6.py --subset 10pc --iterations 100
```

**Terminal 2** (monitoring):
```bash
Get-Content results\stage6_rl_search_10pc.log -Wait -Tail 30
```

**Terminal 3** (dashboard - optional):
Already running at http://localhost:8502

---

### Step 3: Check Intermediate Results

While it runs, you can check progress:

```powershell
# Get current iteration
Get-Content results\stage6_rl_search_10pc.log | Select-String "Iteration" | Select-Object -Last 1

# Get best F1 so far
python -c "import json; r=json.load(open('results/stage6_rl_search_10pc.json')); print(f'Best F1 so far: {r[\"best_policy\"][\"reward\"]:.4f}')"

# Check how many iterations done
python -c "import json; r=json.load(open('results/stage6_rl_search_10pc.json')); print(f'Iterations complete: {len(r[\"iterations\"])}/100')"
```

---

## 📊 What to Expect

### Quick Test (5 iterations):
- **Time:** 5-10 minutes
- **Expected F1:** 0.15 - 0.25 (highly variable, random initialization)
- **Purpose:** Validation that everything works

### Full Search (100 iterations):
- **Time:** ~2 hours
- **Expected F1:** 0.20 - 0.60 (depends on how well RL learns)
- **Success if:** F1 > 0.55 (close to baseline)
- **Great if:** F1 > 0.5756 (beats no-augmentation!)

### Learning Curve:
- **First 10 iterations:** Random exploration, F1 varies wildly
- **Iterations 10-50:** Controller starts learning patterns
- **Iterations 50-100:** Refinement, convergence to good policies

---

## 🎯 Command Options

### Basic:
```bash
python run_stage6.py --subset 10pc --iterations 100
```

### With specific search space:
```bash
# Use full search space (17 operations)
python run_stage6.py --subset 10pc --iterations 100 --search_space full

# Use art-safe search space (13 operations, excludes Invert/Solarize/etc)
python run_stage6.py --subset 10pc --iterations 100 --search_space art_safe
```

### With different data sizes:
```bash
# 10% data (fastest, recommended)
python run_stage6.py --subset 10pc --iterations 100

# 20% data (2x slower)
python run_stage6.py --subset 20pc --iterations 100

# 50% data (5x slower)
python run_stage6.py --subset 50pc --iterations 100

# Full data (10x slower, not recommended for search)
python run_stage6.py --subset full --iterations 100
```

### With custom parameters:
```bash
# More policies per iteration (slower but more thorough)
python run_stage6.py --subset 10pc --iterations 50 --batch_size 20

# Fewer iterations (faster)
python run_stage6.py --subset 10pc --iterations 50
```

---

## ⏸️ Pause and Resume

### If you need to stop:
- Press **Ctrl+C** in the terminal
- Results are saved after each iteration
- Can resume from last checkpoint (if implemented)

### To check where it stopped:
```bash
python -c "import json; r=json.load(open('results/stage6_rl_search_10pc.json')); print(f'Stopped at iteration {len(r[\"iterations\"])}')"
```

---

## 🐛 Troubleshooting

### "FileNotFoundError: data/splits.json"
**Solution:**
```bash
python run_stage1.py
```
Wait for it to complete (may take 1-2 minutes).

### "Out of memory"
**Solution:**
```bash
# Run on CPU instead of GPU
python run_stage6.py --subset 10pc --iterations 100 --device cpu

# Or reduce batch size
python run_stage6.py --subset 10pc --iterations 100 --batch_size 5
```

### "Process killed"
**Cause:** System ran out of memory
**Solution:** 
- Close other applications
- Use smaller subset (10pc instead of 50pc)
- Reduce batch size

### Search is very slow
**Expected:** Each iteration takes ~10 minutes on 10pc data
**Speed up:**
- Already using 10pc (good!)
- Could reduce to 5 iterations for testing
- Make sure no other heavy processes running

### Results not improving
**After 20 iterations:** Normal, RL needs time to learn
**After 50 iterations:** Check if learning curve shows any trend
**After 100 iterations:** May indicate that augmentation doesn't help this dataset

---

## 📈 Success Metrics

### Minimal Success:
- ✅ Search completes without errors
- ✅ Learning curve shows some improvement
- ✅ Best F1 > 0.20

### Good Success:
- ✅ Best F1 > 0.50
- ✅ Clear learning trend in curve
- ✅ Consistent operation preferences

### Excellent Success:
- ✅ Best F1 > 0.5756 (beats baseline!)
- ✅ Smooth learning curve
- ✅ Policies generalize to full dataset

---

## 🎉 After Search Completes

### Step 1: Analyze Results
```bash
python run_stage11.py
```

**Output:**
- Learning curves
- Operation frequency histograms
- Best policy details
- Comparison with baselines

### Step 2: Compare with Random Search
```bash
python run_stage7.py --num_policies 100
```

**Purpose:** Prove RL is better than random

### Step 3: Train Final Model
```bash
python run_stage8.py --policy_source rl_search --subset full
```

**Purpose:** Validate best policy on full dataset

### Step 4: Generate Report
```bash
python run_stage12.py
```

**Purpose:** Create publication-ready results

---

## 📋 Quick Reference

**Start quick test:**
```bash
python run_stage6.py --subset 10pc --iterations 5
```

**Start full search:**
```bash
python run_stage6.py --subset 10pc --iterations 100
```

**Monitor progress:**
```bash
Get-Content results\stage6_rl_search_10pc.log -Wait -Tail 20
```

**Check current status:**
```bash
python -c "import json; r=json.load(open('results/stage6_rl_search_10pc.json')); print(f'Iteration {len(r[\"iterations\"])}, Best F1: {r[\"best_policy\"][\"reward\"]:.4f}')"
```

**Dashboard:**
```
http://localhost:8502
```

---

## ⏱️ Timeline

| Action | Time | Output |
|--------|------|--------|
| **Quick test** | 10 min | Validation |
| Check results | 1 min | Best F1 |
| **Full search** | 2 hours | Best policies |
| Analyze results | 2 min | Insights |
| Compare methods | 30 min | Proof of concept |
| Final training | 1 hour | Deployed model |
| **Total** | **~4 hours** | **Complete** |

---

## 🎯 Recommended Path

**For first time:**
1. Quick test (10 min) ✓
2. If successful → Full search (2 hours)
3. Analyze results (2 min)
4. Celebrate! 🎉

**If you have time:**
1. Full search (2 hours)
2. Analyze (2 min)
3. Random search (30 min)
4. Compare (1 min)
5. Final training (1 hour)
6. Generate report (1 min)

---

## 🚀 READY TO LAUNCH?

**Everything is set up. Your next command:**

```bash
# Start with quick test
python run_stage6.py --subset 10pc --iterations 5

# Or go straight to full search
python run_stage6.py --subset 10pc --iterations 100
```

**Good luck! 🎨🤖**

---

## 💬 What You'll Learn

By running this search, you'll discover:
- **Which augmentations** work best for Indian art
- **How much improvement** augmentation provides
- **Whether RL** is better than random/hand-crafted policies
- **How to deploy** ML research systems in production

**This is real research - you're discovering new knowledge!** 🔬
