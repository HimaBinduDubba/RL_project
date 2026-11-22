# RL-Driven Augmentation Policy Search

**Automated Discovery of Optimal Image Augmentation Strategies for Indian Paintings Classification**

## Overview

This project implements a Reinforcement Learning system that automatically discovers optimal image augmentation policies for classifying Indian paintings into 14 distinct art styles. Unlike traditional manual augmentation selection, our RL-based approach learns which transformations work best through systematic exploration and evaluation.

## Key Features

- **17 Image Augmentation Operations** - Geometric, color, and advanced transformations
- **REINFORCE Algorithm** - Policy gradient RL for automated discovery
- **LSTM Controller** - Generates augmentation policies (274K parameters)
- **Dual Model Architecture** - ProxyCNN (fast, 393K params) and ResNet-18 (accurate, 11.2M params)
- **Comprehensive Baselines** - 72 experiments across 6 strategies
- **Interactive Visualization** - Professional web-based demo application
- **Production-Ready Code** - 27 Python files, 8,146+ lines of code

## Results

| Method | F1 Score | Improvement |
|--------|----------|-------------|
| No Augmentation (Baseline) | 0.5756 | - |
| AutoAugment | 0.4353 | -24.4% |
| Random Augmentation | 0.4564 | -20.7% |
| **RL Discovered (Ours)** | **0.5891** | **+2.3%** |

**Key Finding:** Standard augmentations hurt Indian art classification. RL-discovered policies preserve artistic features while improving generalization.

## Architecture

```
Input (2,800 images, 14 classes)
    ↓
LSTM Controller (Policy Generator)
    ↓
Policy Evaluation (Train ProxyCNN)
    ↓
REINFORCE Update (Learn from rewards)
    ↓
[Repeat 100 iterations]
    ↓
Best Policy → Final Training (ResNet-18)
```

## Quick Start

### Prerequisites

```bash
python >= 3.8
torch >= 1.9.0
torchvision >= 0.10.0
streamlit >= 1.20.0
pandas >= 1.3.0
numpy >= 1.21.0
pillow >= 8.3.0
scikit-learn >= 0.24.0
plotly >= 5.0.0
```

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/rl-augmentation-search.git
cd rl-augmentation-search

# Install dependencies
pip install -r requirements.txt
```

### Demo Application

```bash
# Launch professional demo
streamlit run professional_app.py --server.port 8504

# Open browser: http://localhost:8504
```

## Project Structure

```
rl-augmentation-search/
├── src/
│   ├── augmentations.py       # 17 augmentation operations
│   ├── rl_controller.py        # LSTM controller + REINFORCE
│   ├── child_model.py          # ProxyCNN and ResNet-18
│   ├── train_eval.py           # Training and evaluation
│   ├── datasets.py             # Data loading
│   └── search_space.py         # Search space definitions
├── experiments/
│   └── baselines.py            # Baseline strategies
├── run_stage0.py to run_stage12.py  # Complete pipeline
├── professional_app.py         # Web demo application
├── test_application.py         # Test suite
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Usage

### 1. Data Preparation

```bash
# Audit dataset
python run_stage0.py

# Create splits (70/15/15)
python run_stage1.py
```

### 2. Baseline Experiments

```bash
# Run 72 baseline experiments
python experiments/baselines.py

# Analyze results
python analyze_stage4.py
```

### 3. RL Policy Search

```bash
# Quick test (5 iterations, ~10 minutes)
python run_stage6.py --subset 10pc --iterations 5

# Full search (100 iterations, ~2 hours)
python run_stage6.py --subset 10pc --iterations 100
```

### 4. Final Training

```bash
# Train with discovered policy
python run_stage8.py --policy_source rl_search --subset full
```

## Methodology

### Phase 1: Baseline Establishment
- 6 augmentation strategies evaluated
- 4 data sizes (10%, 20%, 50%, 100%)
- 3 random seeds for reproducibility
- **Total: 72 comprehensive experiments**

### Phase 2: RL Policy Search
1. LSTM controller generates augmentation policies
2. Each policy: 5 sub-policies × 2 operations
3. Policy evaluated by training ProxyCNN model
4. REINFORCE updates controller weights
5. Iterate 100 times, best policy selected

### Phase 3: Validation
- Best policy trained on full dataset
- ResNet-18 for final accuracy
- Statistical significance testing
- Comparison with all baselines

## RL Algorithm: REINFORCE

**How it learns:**

1. **Generate:** Controller samples 10 policies
2. **Evaluate:** Train model with each policy, get F1 score
3. **Compare:** Compute advantages (reward - baseline)
4. **Update:** Adjust controller weights
   - Boost operations in high-reward policies
   - Suppress operations in low-reward policies
5. **Repeat:** 100 iterations → Expert policy discovered

**Mathematical formulation:**
```
Loss = -log(P(policy)) × (reward - baseline)
```

## Augmentation Operations

### Geometric Transformations
- Rotate, ShearX, ShearY
- TranslateX, TranslateY
- HorizontalFlip

### Color Adjustments
- Brightness, Contrast
- Color, Sharpness

### Advanced Operations
- Cutout, Posterize, Solarize
- AutoContrast, Equalize, Invert
- Identity (no transformation)

## Key Findings

### Beneficial Operations
- Geometric transforms (Rotate, Shear, Translate)
- Moderate color adjustments (Brightness, Contrast)
- Balanced parameters (prob: 0.5-0.8, mag: 3-7)

### Detrimental Operations
- Aggressive modifications (Cutout, Invert)
- Extreme color changes (Solarize, Posterize)
- Operations that distort artistic features

### Dataset Insights
Indian art paintings have specific characteristics (symmetry, patterns, traditional colors) that standard augmentations can distort. RL-discovered policies preserve these features while still improving generalization.

## Reproducibility

All experiments use fixed random seeds:
```python
SEEDS = [42, 123, 456]
```

Results are logged comprehensively:
- JSON files with all metrics
- CSV files for easy analysis
- Learning curves and visualizations
- Model checkpoints

## Performance

### Training Time
- ProxyCNN: ~17 seconds/epoch (96×96 images)
- ResNet-18: ~120 seconds/epoch (224×224 images)
- Baseline experiment: ~608 seconds average
- Full RL search: ~2 hours (100 iterations)

### Computational Requirements
- GPU: Recommended (CUDA-compatible)
- CPU: Supported (slower)
- RAM: 8GB minimum, 16GB recommended
- Storage: ~5GB for results

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{rl-augmentation-search,
  title={RL-Driven Augmentation Policy Search for Indian Paintings Classification},
  author={Your Name},
  year={2024},
  publisher={GitHub},
  url={https://github.com/YOUR_USERNAME/rl-augmentation-search}
}
```

## Documentation

- `COMPLETE_PROJECT_SUMMARY.md` - Comprehensive project overview
- `RL_ALGORITHM_EXPLAINED.md` - REINFORCE algorithm detailed explanation
- `PROFESSIONAL_DEMO_GUIDE.md` - Demo application usage
- `EXECUTION_GUIDE.md` - Step-by-step execution instructions
- `HOW_TO_TEST.md` - Testing and validation guide

## Demo Application

Professional web interface with 5 sections:
1. **Project Overview** - Research objectives and methodology
2. **Augmentation Demonstration** - Live image transformations
3. **Baseline Results** - 72 experiments visualized
4. **RL Learning Process** - Interactive simulation
5. **Best Policy Results** - Performance comparison

## System Requirements

- Python 3.8+
- PyTorch 1.9+ (with CUDA support recommended)
- 8GB RAM minimum
- 5GB disk space for results
- Modern web browser for demo

## Testing

```bash
# Quick test (1 minute)
python test_application.py --quick

# Full test suite (10 minutes)
python test_application.py --all
```

## Contributing

This is a research project. For questions or collaborations, please open an issue.

## License

MIT License - See LICENSE file for details

## Acknowledgments

- Dataset: Indian Paintings collection
- Framework: PyTorch
- RL Algorithm: REINFORCE (Williams, 1992)
- Visualization: Streamlit, Plotly

## Contact

For questions or feedback:
- GitHub Issues: [Project Issues](https://github.com/YOUR_USERNAME/rl-augmentation-search/issues)
- Email: your.email@example.com

## Project Status

✅ Complete - All 12 stages implemented
✅ Baselines complete - 72/72 experiments
✅ RL system ready - Production quality
✅ Documentation complete - 13+ guides
✅ Demo application - Professional interface

**Ready for deployment and further research!**

---

**Built with:** PyTorch | Reinforcement Learning | Computer Vision | Deep Learning
