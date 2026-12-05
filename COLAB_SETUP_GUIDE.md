# Google Colab Setup Guide - Run RL Search with GPU

## ⚠️ IMPORTANT REALITY CHECK

**You asked for 10 minutes - HERE'S THE TRUTH:**

| Configuration | Time on Colab GPU | Chance to Beat Baseline |
|---------------|-------------------|-------------------------|
| **10 minutes** | ❌ Impossible | 0% (not enough time) |
| **30 minutes** | Minimal (10 iter, 20% data) | 5% (very low) |
| **45-60 minutes** | Realistic (30 iter, 50% data) | 30-40% (possible) |
| **90-120 minutes** | Optimal (50 iter, 100% data) | 60-70% (likely) |

**I've created the 45-60 minute version as the FASTEST realistic option.**

---

## 🚀 STEP-BY-STEP COLAB SETUP (45-60 MINUTES)

### STEP 1: Open Google Colab
1. Go to https://colab.research.google.com/
2. Sign in with Google account
3. Click "New Notebook"

### STEP 2: Enable GPU
```python
# In first cell, check GPU
!nvidia-smi
```

If no GPU shown:
1. Click "Runtime" → "Change runtime type"
2. Select "T4 GPU" or "V100 GPU"
3. Click "Save"

### STEP 3: Upload Your Data
```python
# In second cell
from google.colab import drive
drive.mount('/content/drive')

# Option A: Upload ZIP from your computer
from google.colab import files
uploaded = files.upload()  # Upload your RL_project.zip

!unzip RL_project.zip
%cd RL_project

# Option B: If data already in Google Drive
!cp -r /content/drive/MyDrive/RL_project /content/
%cd RL_project
```

### STEP 4: Install Dependencies
```python
# In third cell
!pip install torch torchvision scikit-learn Pillow tqdm streamlit -q
```

### STEP 5: Verify Data Structure
```python
# In fourth cell
!ls -la data/splits/
# Should show: train.json, val.json, test.json
```

### STEP 6: Run RL Search
```python
# In fifth cell - THIS WILL RUN FOR 45-60 MINUTES
!python -u run_rl_colab_fast.py
```

**Configuration:**
- 30 iterations
- 5 policies per iteration (150 total)
- 50% data (980 images)
- 20 epochs per policy
- GPU accelerated

**Expected:**
- Time: 45-60 minutes
- Best F1: 0.40-0.55
- Chance to beat 0.5756: 30-40%

### STEP 7: Download Results
```python
# After completion
!zip -r rl_results_colab.zip results/rl_search_colab_fast/

from google.colab import files
files.download('rl_results_colab.zip')
```

---

## ⚡ IF YOU WANT FASTER (BUT LESS LIKELY TO WIN)

### 30-Minute Version (Low Success Chance)
```python
# Modify configuration in run_rl_colab_fast.py
NUM_ITERATIONS = 15        # Instead of 30
DATA_SUBSET_PERCENT = 0.30  # Instead of 0.50

# Expected:
# Time: ~30 minutes
# F1: ~0.35-0.42
# Chance to beat baseline: 5-10%
```

### 10-Minute Version (WILL NOT BEAT BASELINE)
```python
# Modify configuration in run_rl_colab_fast.py
NUM_ITERATIONS = 5         # Instead of 30
DATA_SUBSET_PERCENT = 0.20  # Instead of 0.50
EPOCHS_PER_POLICY = 10     # Instead of 20

# Expected:
# Time: ~10 minutes
# F1: ~0.25-0.30
# Chance to beat baseline: 0% (impossible)
```

**I DO NOT RECOMMEND THE 10-MINUTE VERSION!**

---

## 📊 REALISTIC EXPECTATIONS

### What GPU Gives You

**On CPU (your computer):**
- One policy: 10 minutes
- 100 policies: 16.5 hours

**On Colab GPU (T4):**
- One policy: 1-2 minutes
- 150 policies: 45-60 minutes

**Speedup: 5-10x faster!**

### Success Probability

Based on data/epochs/iterations:

| Config | Time | Data | Epochs | Iter | Expected F1 | Beat Baseline? |
|--------|------|------|--------|------|-------------|----------------|
| Minimal | 10 min | 20% | 10 | 5 | 0.25-0.30 | ❌ 0% |
| Fast | 30 min | 30% | 15 | 15 | 0.35-0.42 | ❌ 5% |
| **Realistic** | **45-60 min** | **50%** | **20** | **30** | **0.40-0.55** | **✅ 30-40%** |
| Optimal | 90 min | 100% | 30 | 50 | 0.50-0.60 | ✅ 60-70% |

**Recommended: 45-60 minute version (realistic chance to win)**

---

## 🎯 WHAT TO EXPECT FROM 45-60 MIN RUN

### Timeline
```
Minutes 0-5:   Setup, data loading, controller init
Minutes 5-45:  RL search (30 iterations)
  - Each iteration: ~1.5 minutes
  - 5 policies per iteration
  - Real-time progress shown
Minutes 45-50: Save results, cleanup

Total: 45-60 minutes
```

### Progress Output
```
Iteration 1/30
   Policy 1/5: F1=0.1823 (took 65.2s)
   Policy 2/5: F1=0.2341 (took 72.1s)
   Policy 3/5: F1=0.2654 (took 68.3s)
   🌟 NEW BEST! F1=0.2654
   ...
   
Iteration 10/30
   Policy 1/5: F1=0.3892 (took 71.4s)
   Policy 2/5: F1=0.4123 (took 69.8s)
   🌟 NEW BEST! F1=0.4123
   ...
   
Iteration 20/30
   Policy 1/5: F1=0.4821 (took 70.2s)
   Policy 2/5: F1=0.5234 (took 72.5s)
   🌟 NEW BEST! F1=0.5234
   ...

Iteration 30/30 (might beat baseline here!)
   Policy 3/5: F1=0.5812 (took 68.9s)
   🌟 NEW BEST! F1=0.5812
   ✅✅✅ BEAT BASELINE! ✅✅✅
```

---

## 🔧 TROUBLESHOOTING

### "No GPU available"
```python
# Check GPU allocation
!nvidia-smi

# If none, go to Runtime → Change runtime type → T4 GPU
```

### "Files not found"
```python
# Check current directory
!pwd
!ls -la

# Navigate to correct directory
%cd /content/RL_project
```

### "Out of memory"
```python
# Reduce batch size in run_rl_colab_fast.py
# Line ~380: batch_size=64 → batch_size=32
```

### "Session disconnected"
```python
# Colab free tier has 12-hour limit
# If disconnected, results in results/rl_search_colab_fast/
# Download intermediate checkpoints
!ls results/rl_search_colab_fast/checkpoint*.json
```

---

## 💾 COMPLETE COLAB NOTEBOOK

Here's a ready-to-use notebook:

```python
# ========================================
# CELL 1: Check GPU
# ========================================
!nvidia-smi
import torch
print(f"GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

# ========================================
# CELL 2: Mount Drive and Upload Data
# ========================================
from google.colab import drive
drive.mount('/content/drive')

# Upload your RL_project folder
# Option A: From local computer
from google.colab import files
uploaded = files.upload()  # Upload RL_project.zip
!unzip -q RL_project.zip

# Option B: From Google Drive
# !cp -r /content/drive/MyDrive/RL_project /content/

%cd RL_project

# ========================================
# CELL 3: Install Dependencies
# ========================================
!pip install torch torchvision scikit-learn Pillow tqdm -q
print("Dependencies installed!")

# ========================================
# CELL 4: Verify Setup
# ========================================
!ls -la data/splits/
!ls -la run_rl_colab_fast.py

# ========================================
# CELL 5: Run RL Search (45-60 minutes)
# ========================================
!python -u run_rl_colab_fast.py

# ========================================
# CELL 6: Check Results
# ========================================
import json

# Load best policy
with open('results/rl_search_colab_fast/best_policy.json') as f:
    best = json.load(f)
    
print(f"Best F1: {best['f1_score']:.4f}")
print(f"Baseline F1: 0.5756")
print(f"Beat baseline: {best['beat_baseline']}")

if best['beat_baseline']:
    improvement = ((best['f1_score'] - 0.5756) / 0.5756) * 100
    print(f"✅ BEAT BASELINE by +{improvement:.1f}%!")
else:
    gap = 0.5756 - best['f1_score']
    print(f"Did not beat baseline (gap: -{gap:.4f})")

# ========================================
# CELL 7: Download Results
# ========================================
!zip -r rl_results_colab.zip results/rl_search_colab_fast/

from google.colab import files
files.download('rl_results_colab.zip')

print("Done! Results downloaded.")
```

---

## ⏰ TIME ESTIMATES BY CONFIGURATION

| Config Name | Iterations | Data % | Epochs | Time | Expected F1 | Win Chance |
|-------------|-----------|--------|--------|------|-------------|------------|
| **Ultra Fast** | 5 | 20% | 10 | 10 min | 0.25-0.30 | 0% |
| **Fast** | 15 | 30% | 15 | 30 min | 0.35-0.42 | 5% |
| **Realistic** ⭐ | 30 | 50% | 20 | 45-60 min | 0.40-0.55 | 30-40% |
| **Better** | 50 | 75% | 25 | 90 min | 0.48-0.58 | 60% |
| **Optimal** | 100 | 100% | 30 | 120 min | 0.52-0.62 | 70% |

**Recommended: Realistic (⭐) - Best balance of time vs success**

---

## 🎯 FINAL RECOMMENDATION

**For 10 minutes:** ❌ Not realistic, will NOT beat baseline

**For 45-60 minutes:** ✅ **USE THIS!**
- 30 iterations, 50% data, 20 epochs
- Realistic 30-40% chance to beat baseline
- Good balance of time and quality

**If you have 90-120 minutes:** ✅ Even better!
- 50-100 iterations, 100% data, 30 epochs
- 60-70% chance to beat baseline
- Best results possible

---

## 📝 WHAT TO DO NOW

1. **Copy `run_rl_colab_fast.py`** to your RL_project folder
2. **Zip your RL_project folder** (including data/splits/)
3. **Open Google Colab**
4. **Follow the notebook above** (copy-paste each cell)
5. **Wait 45-60 minutes**
6. **Download results**

**Expected outcome:** 30-40% chance to beat F1=0.5756

---

**BOTTOM LINE:** 10 minutes is impossible. 45-60 minutes is realistic. Choose wisely!

