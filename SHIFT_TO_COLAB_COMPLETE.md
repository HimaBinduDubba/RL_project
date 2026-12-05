# Complete Guide: Shift Everything to Google Colab

## 📦 STEP-BY-STEP PROCESS

---

## STEP 1: Prepare Files on Your Computer

### 1.1 Create a Clean Project Folder

On your computer, organize files:

```
RL_project_for_colab/
├── data/
│   └── splits/
│       ├── train.json
│       ├── val.json
│       └── test.json
├── Indian Paintings_Final-20261120T062225Z-1-001/
│   └── Indian Paintings_Final/
│       ├── bhil/
│       ├── cheriyal/
│       ├── chittara/
│       └── ... (all 14 class folders with images)
└── run_rl_colab_fast.py
```

### 1.2 Zip the Project

**On Windows:**
```powershell
# In PowerShell
cd C:\Users\Himabindu\Desktop\RL_project
Compress-Archive -Path "data", "Indian Paintings_Final-20261120T062225Z-1-001", "run_rl_colab_fast.py" -DestinationPath "RL_project_colab.zip"
```

**Result:** `RL_project_colab.zip` (should be ~500-800 MB)

---

## STEP 2: Upload to Google Drive (RECOMMENDED)

### Why Google Drive?
- Faster than uploading to Colab directly
- Can reuse for multiple runs
- More reliable connection

### 2.1 Upload to Google Drive

1. Go to https://drive.google.com
2. Create folder: "Colab_Projects"
3. Upload `RL_project_colab.zip` to this folder
4. Wait for upload to complete (5-10 minutes depending on internet)

---

## STEP 3: Open Google Colab

1. Go to https://colab.research.google.com
2. Sign in with same Google account
3. Click **"New Notebook"**
4. Rename notebook: "RL_Search_Indian_Paintings"

---

## STEP 4: Enable GPU

1. Click **Runtime** → **Change runtime type**
2. Select **Hardware accelerator: T4 GPU** (or V100 if available)
3. Click **Save**

---

## STEP 5: Setup Colab Notebook

Copy-paste each cell below into your Colab notebook:

---

### CELL 1: Check GPU and Setup
```python
# Check GPU availability
import torch
print("="*60)
print("🔥 GPU CHECK")
print("="*60)
print(f"GPU Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("⚠️  NO GPU! Go to Runtime → Change runtime type → Select GPU")

# Check CUDA
!nvidia-smi
```

**Run this cell first. If no GPU, change runtime type!**

---

### CELL 2: Mount Google Drive
```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

print("\n✅ Drive mounted successfully!")
print("\nYour files are at: /content/drive/MyDrive/")
```

**Authorize when prompted**

---

### CELL 3: Extract Project Files
```python
# Navigate and extract project
import os
from pathlib import Path

# Change to working directory
os.chdir('/content')

# Copy zip from Drive (adjust path if you put it elsewhere)
!cp "/content/drive/MyDrive/Colab_Projects/RL_project_colab.zip" /content/

# Extract
print("Extracting files...")
!unzip -q RL_project_colab.zip

# Verify
print("\n✅ Files extracted!")
print("\nDirectory structure:")
!ls -la

# Check if data exists
if Path("data/splits/train.json").exists():
    print("\n✅ Data splits found!")
else:
    print("\n❌ Data splits NOT found! Check your zip structure.")
```

---

### CELL 4: Install Dependencies
```python
# Install required packages
print("Installing dependencies...")
!pip install -q torch torchvision scikit-learn Pillow numpy

print("\n✅ Dependencies installed!")

# Verify imports
import torch
import torchvision
import sklearn
from PIL import Image
import numpy as np

print("\n✅ All imports working!")
```

---

### CELL 5: Verify Data
```python
# Verify data structure
import json
from pathlib import Path

print("="*60)
print("📂 DATA VERIFICATION")
print("="*60)

# Check splits
splits_dir = Path("data/splits")
print(f"\nSplits directory: {splits_dir}")
print(f"Exists: {splits_dir.exists()}")

if splits_dir.exists():
    print("\nFiles in splits:")
    for f in splits_dir.glob("*.json"):
        size = f.stat().st_size / 1024
        print(f"  {f.name}: {size:.1f} KB")
    
    # Load and check train split
    with open("data/splits/train.json") as f:
        train_data = json.load(f)
    print(f"\n✅ Training samples: {len(train_data)}")
    
    # Check if image paths exist
    sample_path = train_data[0]['path']
    sample_exists = Path(sample_path).exists()
    print(f"Sample image path: {sample_path}")
    print(f"Sample exists: {sample_exists}")
    
    if not sample_exists:
        # Paths might need updating
        print("\n⚠️  Image paths need updating!")
        print("This is normal - will fix in next cell")
else:
    print("\n❌ Splits directory not found!")
```

---

### CELL 6: Fix Image Paths (if needed)
```python
# Fix image paths to match Colab structure
import json
from pathlib import Path

def fix_paths(split_file):
    """Update image paths to Colab structure"""
    with open(split_file, 'r') as f:
        data = json.load(f)
    
    # Update paths
    for item in data:
        old_path = item['path']
        # Extract just the relative path after 'Indian Paintings_Final'
        parts = old_path.split('Indian Paintings_Final')
        if len(parts) > 1:
            relative_path = parts[1].lstrip('\\').lstrip('/')
            new_path = f"/content/Indian Paintings_Final-20261120T062225Z-1-001/Indian Paintings_Final/{relative_path}"
            item['path'] = new_path.replace('\\', '/')
    
    # Save
    with open(split_file, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✅ Fixed {split_file}")
    return len(data)

# Fix all splits
print("Fixing image paths...")
train_count = fix_paths("data/splits/train.json")
val_count = fix_paths("data/splits/val.json")
test_count = fix_paths("data/splits/test.json")

print(f"\n✅ Paths fixed!")
print(f"  Train: {train_count} samples")
print(f"  Val: {val_count} samples")
print(f"  Test: {test_count} samples")

# Verify one image can be loaded
from PIL import Image
with open("data/splits/train.json") as f:
    train_data = json.load(f)
    
sample_path = train_data[0]['path']
try:
    img = Image.open(sample_path)
    print(f"\n✅ Successfully loaded sample image: {img.size}")
except Exception as e:
    print(f"\n❌ Error loading image: {e}")
```

---

### CELL 7: Run RL Search (45-60 minutes)
```python
# Run the RL search
print("="*80)
print("🚀 STARTING RL SEARCH")
print("="*80)
print("\nThis will take 45-60 minutes.")
print("You can close this tab - Colab will keep running.")
print("Come back in 1 hour to check results!")
print("\n" + "="*80 + "\n")

!python -u run_rl_colab_fast.py
```

**THIS WILL RUN FOR 45-60 MINUTES!**

You can:
- Close the tab (Colab keeps running)
- Check progress anytime by opening the notebook again
- See real-time output

---

### CELL 8: Check Results (Run After Completion)
```python
# Check if completed
import json
from pathlib import Path

results_file = Path("results/rl_search_colab_fast/best_policy.json")

if results_file.exists():
    print("="*60)
    print("✅ RL SEARCH COMPLETED!")
    print("="*60)
    
    # Load results
    with open(results_file) as f:
        best = json.load(f)
    
    print(f"\n🏆 RESULTS:")
    print(f"   Best F1 Score: {best['f1_score']:.4f}")
    print(f"   Baseline F1:   0.5756")
    
    if best['beat_baseline']:
        improvement = ((best['f1_score'] - 0.5756) / 0.5756) * 100
        print(f"\n   ✅✅✅ BEAT BASELINE by +{improvement:.1f}%! ✅✅✅")
    else:
        gap = 0.5756 - best['f1_score']
        print(f"\n   Gap to baseline: -{gap:.4f}")
        print(f"   Did not beat baseline")
    
    # Show learning progress
    history_file = Path("results/rl_search_colab_fast/search_history.json")
    if history_file.exists():
        with open(history_file) as f:
            history = json.load(f)
        
        print(f"\n📈 LEARNING PROGRESS:")
        print(f"   Iteration 1:  F1 = {history[0]['best_reward']:.4f}")
        print(f"   Iteration 10: F1 = {history[9]['best_reward']:.4f}")
        print(f"   Iteration 20: F1 = {history[19]['best_reward']:.4f}")
        print(f"   Iteration 30: F1 = {history[29]['best_reward']:.4f}")
        
        # Find best iteration
        best_iter = max(history, key=lambda x: x['best_reward'])
        print(f"\n   Best at iteration {best_iter['iteration']}: F1 = {best_iter['best_reward']:.4f}")

else:
    print("⚠️  Search not completed yet or no results found.")
    print("Check if the previous cell is still running.")
```

---

### CELL 9: Download Results
```python
# Zip and download results
!zip -r rl_results_colab.zip results/rl_search_colab_fast/

print("\n📦 Results zipped!")
print("Downloading...")

from google.colab import files
files.download('rl_results_colab.zip')

print("\n✅ Download complete!")
print("\nResults include:")
print("  - best_policy.json (best augmentation policy)")
print("  - search_history.json (all iterations)")
print("  - checkpoint files (every 5 iterations)")
```

---

### CELL 10: Save to Google Drive (Backup)
```python
# Also save to Drive as backup
!cp -r results/rl_search_colab_fast /content/drive/MyDrive/Colab_Projects/

print("✅ Results backed up to Google Drive!")
print("\nLocation: MyDrive/Colab_Projects/rl_search_colab_fast/")
```

---

## 📝 ALTERNATIVE: Upload Directly to Colab (Slower)

If you don't want to use Google Drive:

### CELL 2 (Alternative): Upload Files Directly
```python
from google.colab import files
import zipfile

print("Click 'Choose Files' and select RL_project_colab.zip")
print("⚠️  This may take 10-20 minutes to upload!")

uploaded = files.upload()

# Extract
print("\nExtracting...")
!unzip -q RL_project_colab.zip

print("\n✅ Files uploaded and extracted!")
!ls -la
```

**Note:** This is slower than Google Drive method!

---

## ⏱️ COMPLETE TIMELINE

| Step | Time | What Happens |
|------|------|--------------|
| 1-2 | 10 min | Zip and upload to Drive |
| 3-6 | 5 min | Setup Colab, mount, extract |
| 7 | **45-60 min** | **RL search running** |
| 8-10 | 2 min | Check results, download |
| **Total** | **~60-80 min** | **End-to-end** |

---

## 🎯 WHAT YOU'LL GET

After 45-60 minutes:
- Best augmentation policy discovered by RL
- F1 score (hopefully > 0.5756!)
- Complete search history (30 iterations)
- Learning curves and progress
- All checkpoints saved

**Expected F1:** 0.40-0.55 (30-40% chance to beat 0.5756)

---

## 🔧 TROUBLESHOOTING

### "Runtime disconnected"
- Colab free tier: 12 hours max
- Just reconnect and results are saved
- Check `results/rl_search_colab_fast/`

### "Out of memory"
- Reduce batch size in `run_rl_colab_fast.py`
- Change `batch_size=64` to `batch_size=32` (line ~380)

### "No space left"
- Colab free: ~100GB space
- Your project: ~1-2GB
- Should be fine!

### "Files not found"
- Run Cell 6 to fix paths
- Check extraction worked: `!ls -la`

### "Taking too long"
- 45-60 min is normal
- Check progress: Look at Cell 7 output
- Be patient!

---

## 📱 MONITORING FROM PHONE

You can monitor from your phone:
1. Open Colab on phone browser
2. See real-time progress
3. Check results when done
4. Download from Drive later

---

## 💡 PRO TIPS

1. **Keep browser tab open** - Prevents disconnection
2. **Use Google Drive** - Faster than direct upload
3. **Check GPU first** - Don't start without GPU!
4. **Save to Drive** - Backup in case of disconnect
5. **Be patient** - 45-60 min is realistic time

---

## ✅ FINAL CHECKLIST

Before starting:
- [ ] Project zipped (~500-800 MB)
- [ ] Uploaded to Google Drive
- [ ] Colab notebook created
- [ ] GPU enabled (T4 or V100)
- [ ] All cells ready to run

During run:
- [ ] Cell 1: GPU confirmed
- [ ] Cell 2: Drive mounted
- [ ] Cell 3: Files extracted
- [ ] Cell 4: Dependencies installed
- [ ] Cell 5-6: Data verified
- [ ] Cell 7: RL search running (45-60 min)

After completion:
- [ ] Cell 8: Results checked
- [ ] Cell 9: Results downloaded
- [ ] Cell 10: Backed up to Drive

---

## 🚀 QUICK START (Copy This Entire Notebook)

Save this as `RL_Search_Colab.ipynb` or copy-paste all cells above into a new Colab notebook.

**Then:**
1. Upload zip to Google Drive
2. Run cells 1-6 (5 minutes)
3. Run cell 7 (45-60 minutes)
4. Run cells 8-10 (2 minutes)

**Total time: ~60-80 minutes**

**Expected: 30-40% chance to beat baseline F1 of 0.5756**

---

## 📞 NEED HELP?

If anything fails:
1. Check GPU is enabled
2. Verify files extracted correctly
3. Run path fixing cell (Cell 6)
4. Check error messages in Cell 7 output

**Common issue:** Image paths - Cell 6 fixes this automatically

---

**READY TO START? Follow the steps above! 🚀**

