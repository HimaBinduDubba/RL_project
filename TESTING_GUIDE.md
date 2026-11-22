# Complete Testing Guide

This guide shows you how to test every component of your RL augmentation search application.

---

## Quick Start - 3 Testing Options

### Option 1: Interactive Menu (RECOMMENDED)
```bash
python test_application.py --interactive
```

This gives you a menu to test individual components:
```
1. Quick Test (Augmentation + Models) - 1 minute
2. Full Test Suite - 5-10 minutes
3. Just Augmentation Engine
4. Just Model Architectures
5. Just RL Controller
6. Just Training Pipeline
7. Analyze Baseline Results
8. Mini RL Search Demo (3-5 minutes)
```

### Option 2: Quick Test (1 minute)
```bash
python test_application.py --quick
```
Tests core components: augmentation, models, RL controller

### Option 3: Full Automated Test (10+ minutes)
```bash
python test_application.py --all
```
Runs all tests including training pipeline

---

## Detailed Component Testing

### 1. Test Augmentation Engine

**What it tests**: All 17 augmentation operations, policy creation, search spaces

**Command**:
```bash
python -c "from test_application import test_augmentation_engine; test_augmentation_engine()"
```

**Expected output**:
- ✓ 17 operations available
- ✓ Policy class working
- ✓ Search spaces configured (Full: 17 ops, Art-safe: 13 ops)

**Manual test** - Test a single operation:
```bash
python
>>> from src.augmentations import apply_operation, get_available_operations
>>> from PIL import Image
>>> import numpy as np
>>> 
>>> # Create test image
>>> img = Image.new('RGB', (224, 224), color='red')
>>> 
>>> # Test rotation
>>> rotated = apply_operation(img, 'Rotate', magnitude=5)
>>> rotated.size  # Should be (224, 224)
>>> 
>>> # List all operations
>>> ops = get_available_operations()
>>> print(f"Operations: {len(ops)}")  # Should be 17
```

---

### 2. Test Model Architectures

**What it tests**: ProxyCNN and ResNet-18 forward passes

**Command**:
```bash
python -c "from test_application import test_models; test_models()"
```

**Expected output**:
- ✓ ProxyCNN: 392,974 parameters
- ✓ ResNet-18: 11,183,694 parameters
- ✓ Both forward passes successful

**Manual test** - Load and test a model:
```bash
python
>>> from src.child_model import get_proxy_model, get_final_model
>>> import torch
>>> 
>>> # Test ProxyCNN
>>> model = get_proxy_model(num_classes=14)
>>> print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
>>> 
>>> # Test forward pass
>>> x = torch.randn(4, 3, 96, 96)  # Batch of 4 images
>>> output = model(x)
>>> print(f"Output shape: {output.shape}")  # Should be [4, 14]
>>> 
>>> # Test ResNet-18
>>> model = get_final_model(num_classes=14)
>>> x = torch.randn(2, 3, 224, 224)
>>> output = model(x)
>>> print(f"Output shape: {output.shape}")  # Should be [2, 14]
```

---

### 3. Test RL Controller

**What it tests**: LSTM controller, policy generation, REINFORCE trainer

**Command**:
```bash
python -c "from test_application import test_rl_controller; test_rl_controller()"
```

**Expected output**:
- ✓ Controller created with 274,086 parameters
- ✓ Policies generated successfully
- ✓ REINFORCE training step completed

**Manual test** - Generate policies:
```bash
python
>>> from src.rl_controller import LSTMController
>>> from src.search_space import get_search_space
>>> import torch
>>> 
>>> # Create controller
>>> ops = get_search_space('full')
>>> controller = LSTMController(
...     num_operations=len(ops),
...     num_subpolicies=5,
...     ops_per_subpolicy=2
... )
>>> 
>>> # Generate policies
>>> policies = controller.sample_policies(num_policies=3)
>>> print(f"Generated {len(policies)} policies")
>>> 
>>> # Decode a policy
>>> decoded = controller.decode_policies(policies)[0]
>>> print("\nSample policy:")
>>> for i, subpol in enumerate(decoded, 1):
>>>     print(f"  Sub-policy {i}: {subpol}")
```

---

### 4. Test Training Pipeline

**What it tests**: Complete end-to-end training with real data

**Command**:
```bash
python -c "from test_application import test_training_pipeline; test_training_pipeline()"
```

**Expected output**:
- ✓ Dataset loaded (140 train, 420 val)
- ✓ Training completes (3 epochs, ~50 seconds)
- ✓ Metrics computed correctly

**Manual test** - Run short training:
```bash
python
>>> from src.datasets import get_split_loaders
>>> from src.child_model import get_proxy_model
>>> from src.train_eval import train_model
>>> 
>>> # Load data
>>> train_loader, val_loader = get_split_loaders(
...     'train', subset_size='10pc', augmentation_strategy='none',
...     batch_size=32, model_type='proxy'
... )
>>> 
>>> # Create model
>>> model = get_proxy_model(num_classes=14)
>>> 
>>> # Train for 3 epochs
>>> results = train_model(
...     model=model,
...     train_loader=train_loader,
...     val_loader=val_loader,
...     epochs=3,
...     device='cpu'
... )
>>> 
>>> print(f"Best val F1: {results['best_val_f1']:.4f}")
```

---

### 5. Test Baseline Results

**What it tests**: Analysis of completed 72 baseline experiments

**Command**:
```bash
python analyze_stage4.py
```

**Or**:
```bash
python -c "from test_application import test_baseline_results; test_baseline_results()"
```

**Expected output**:
- ✓ 72 experiments loaded
- ✓ Results by strategy displayed
- ✓ Top 5 results shown
- ✓ Data scaling curve computed

**Manual test** - Load and analyze results:
```bash
python
>>> import pandas as pd
>>> 
>>> # Load results
>>> df = pd.read_csv('results/baselines.csv')
>>> print(f"Total experiments: {len(df)}")
>>> 
>>> # Best result
>>> best = df.loc[df['final_val_f1'].idxmax()]
>>> print(f"\nBest: {best['strategy']} @ {best['subset_size']}")
>>> print(f"F1: {best['final_val_f1']:.4f}")
>>> 
>>> # Average by strategy
>>> print("\nMean F1 by strategy:")
>>> print(df.groupby('strategy')['final_val_f1'].mean().sort_values(ascending=False))
```

---

### 6. Test Complete RL Workflow (Mini Demo)

**What it tests**: Full RL search loop (2 iterations, 2 policies each)

**Command**:
```bash
python test_application.py --interactive
# Then select option 8
```

**Expected output**:
- ✓ Datasets loaded
- ✓ RL controller created
- ✓ 2 iterations completed
- ✓ Policies evaluated and controller updated

**Warning**: Takes 3-5 minutes to run

---

## Testing Individual Stages

### Test Stage 0 (Dataset Audit)
```bash
python run_stage0.py
```
**Output**: `results/stage0_audit.json`
- Image counts, class distribution, duplicates

### Test Stage 1 (Data Splitting)
```bash
python run_stage1.py
```
**Output**: `data/splits.json` and dataset statistics
- Train/val/test split info, normalization values

### Test Stage 2 (Augmentation Engine)
```bash
python run_stage2.py
```
**Output**: Sample images with augmentations in `results/stage2_samples/`

### Test Stage 3 (Models & Training)
```bash
python run_stage3.py
```
**Output**: Quick training runs to validate models work

### Test Stage 4 (Baselines)
**Already complete!** 72/72 experiments done
```bash
python check_progress.py  # Check status
python analyze_stage4.py  # Analyze results
```

### Test Stage 5 (RL Controller)
```bash
python run_stage5_test.py
```
**Output**: Controller tests and policy generation demos

### Test Stage 6 (RL Search) - READY TO RUN
```bash
# Quick test (5 iterations)
python run_stage6.py --subset 10pc --iterations 5

# Full search (100 iterations, ~2 hours)
python run_stage6.py --subset 10pc --iterations 100
```

---

## Comprehensive Testing Scenarios

### Scenario 1: Verify Installation
**Time**: 30 seconds
```bash
# Check all dependencies
python -c "import torch; import torchvision; import PIL; import pandas; print('All imports OK')"

# Check data exists
python -c "import os; print('Data exists:', os.path.exists('Indian Paintings_Final-20261120T062225Z-1-001/Indian Paintings_Final'))"

# Check splits exist
python -c "import json; splits = json.load(open('data/splits.json')); print(f'Classes: {len(splits[\"train\"])}')"
```

### Scenario 2: Quick Sanity Check
**Time**: 1 minute
```bash
python test_application.py --quick
```

### Scenario 3: Full Component Validation
**Time**: 10 minutes
```bash
python test_application.py --all
```

### Scenario 4: End-to-End Mini Pipeline
**Time**: 5 minutes
```bash
# Test complete workflow with minimal iterations
python quick_rl_test.py
```

### Scenario 5: Production Readiness Check
**Time**: 15 minutes
```bash
# 1. Quick component test
python test_application.py --quick

# 2. Check baseline results
python analyze_stage4.py

# 3. Run mini RL search
python run_stage6.py --subset 10pc --iterations 5

# 4. Verify outputs exist
ls results/
```

---

## Monitoring and Debugging

### Monitor Progress During Long Runs

**Check baseline progress** (if running):
```bash
python check_progress.py
```

**Monitor RL search** (if running):
```bash
# Check log file
Get-Content results/stage6_rl_search_10pc.log -Tail 20

# Watch live updates
Get-Content results/stage6_rl_search_10pc.log -Wait
```

### View Results

**Baseline results**:
```bash
# Open in Excel or pandas
python -c "import pandas as pd; df = pd.read_csv('results/baselines.csv'); print(df.head())"
```

**Stage outputs**:
```bash
# List all results
ls results/

# View specific stage output
Get-Content results/stage0_audit.json
Get-Content results/stage1_splits_summary.txt
```

### Debug Common Issues

**Issue**: "FileNotFoundError: splits.json"
```bash
# Re-run data splitting
python run_stage1.py
```

**Issue**: "CUDA out of memory"
```bash
# Run on CPU instead
python run_stage6.py --subset 10pc --iterations 5 --device cpu
```

**Issue**: "ModuleNotFoundError"
```bash
# Reinstall dependencies
pip install torch torchvision pillow pandas numpy matplotlib scikit-learn tqdm
```

---

## Test Data Verification

### Verify Dataset Structure
```bash
python
>>> import json
>>> with open('data/splits.json', 'r') as f:
...     splits = json.load(f)
>>> 
>>> # Check classes
>>> print(f"Number of classes: {len(splits['train'])}")
>>> print(f"Class names: {list(splits['train'].keys())}")
>>> 
>>> # Check image counts
>>> total_train = sum(len(v) for v in splits['train'].values())
>>> total_val = sum(len(v) for v in splits['val'].values())
>>> total_test = sum(len(v) for v in splits['test'].values())
>>> print(f"\nSplit sizes:")
>>> print(f"  Train: {total_train}")
>>> print(f"  Val: {total_val}")
>>> print(f"  Test: {total_test}")
```

### Verify Augmentations Work
```bash
python
>>> from src.augmentations import Policy
>>> from src.datasets import get_split_loaders
>>> 
>>> # Create test policy
>>> policy = Policy([
...     [('Rotate', 0.8, 5), ('Brightness', 0.6, 3)],
...     [('Cutout', 0.7, 4), ('Contrast', 0.5, 2)]
... ])
>>> 
>>> # Load data with policy
>>> train_loader, _ = get_split_loaders(
...     'train', subset_size='10pc', 
...     augmentation_policy=policy,
...     batch_size=8, model_type='proxy'
... )
>>> 
>>> # Get batch
>>> images, labels = next(iter(train_loader))
>>> print(f"Batch shape: {images.shape}")  # Should be [8, 3, 96, 96]
>>> print(f"Labels shape: {labels.shape}")  # Should be [8]
```

---

## Performance Benchmarks

Based on completed baseline experiments:

### Training Speed
- **ProxyCNN (96x96)**: ~17 seconds/epoch (10% data, batch=32)
- **ResNet-18 (224x224)**: ~120 seconds/epoch (10% data, batch=32)

### Experiment Duration
- **Baseline experiment**: ~600 seconds average (50 epochs)
- **RL policy evaluation**: ~600 seconds per policy
- **Full RL search (100 iterations)**: ~2 hours

### Expected Results
- **No augmentation baseline**: F1 = 0.5756 (full data)
- **Random augmentation**: F1 = 0.4564 (full data)
- **RL target**: Beat F1 > 0.5756

---

## Test Checklist

Before running production RL search, verify:

- [ ] All dependencies installed (`pip list | grep torch`)
- [ ] Dataset accessible (2800 images)
- [ ] Splits created (`data/splits.json` exists)
- [ ] Baseline results complete (72/72 experiments)
- [ ] Models working (`test_application.py --quick`)
- [ ] RL controller working (`test_application.py --quick`)
- [ ] Disk space available (>5GB for results)
- [ ] Time allocated (RL search takes ~2 hours)

**Run the checklist**:
```bash
python
>>> import os, json
>>> checks = {
...     'splits.json exists': os.path.exists('data/splits.json'),
...     'baselines.csv exists': os.path.exists('results/baselines.csv'),
...     'dataset exists': os.path.exists('Indian Paintings_Final-20261120T062225Z-1-001/Indian Paintings_Final'),
... }
>>> for check, passed in checks.items():
...     print(f"{'✓' if passed else '✗'} {check}")
```

---

## Next Steps After Testing

Once all tests pass:

1. **Analyze baselines**:
   ```bash
   python analyze_stage4.py
   ```

2. **Run RL search** (Stage 6):
   ```bash
   python run_stage6.py --subset 10pc --iterations 100
   ```

3. **Run random search** (Stage 7):
   ```bash
   python run_stage7.py --num_policies 100
   ```

4. **Compare methods**:
   ```bash
   python compare_search_methods.py
   ```

5. **Final training** (Stage 8):
   ```bash
   python run_stage8.py --policy_source rl_search --subset full
   ```

6. **Generate report** (Stage 12):
   ```bash
   python run_stage12.py
   ```

---

## Getting Help

**View documentation**:
- `README.md` - Project overview
- `PROJECT_STATUS.md` - Current status
- `EXECUTION_GUIDE.md` - How to run each stage
- `APPLICATION_TEST_RESULTS.md` - Test results summary
- `QUICK_REFERENCE.md` - Command reference

**Common commands**:
```bash
# Check what's been run
ls results/

# View baseline results
python analyze_stage4.py

# Test everything quickly
python test_application.py --interactive

# Run RL search
python run_stage6.py --subset 10pc --iterations 100
```

---

## Summary

**Quick testing** (1 minute):
```bash
python test_application.py --quick
```

**Interactive testing** (choose what to test):
```bash
python test_application.py --interactive
```

**Full validation** (10 minutes):
```bash
python test_application.py --all
```

**Production readiness**:
```bash
python test_application.py --quick && python analyze_stage4.py
```

All tests passing = Ready for Stage 6 RL search! 🚀
