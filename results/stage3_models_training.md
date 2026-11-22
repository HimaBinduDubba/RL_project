# Stage 3: Models and Training Pipeline

## Models Implemented

### 1. Proxy CNN (for RL search)

**Architecture:**
- 4 convolutional blocks (Conv-BN-ReLU-MaxPool)
- Channel widths: 32 → 64 → 128 → 256
- Global average pooling
- Fully connected classifier

**Parameters:** 392,974

**Design Rationale:**
- Fast training (~60s per run on GPU for 20 images/class)
- Sufficient capacity for 14-class problem
- Low memory footprint for multiple parallel evaluations

### 2. ResNet-18 (for final evaluation)

**Variants:**
- (a) From scratch - random initialization
- (b) ImageNet-pretrained - fine-tuning

**Parameters:** 11,183,694

**Usage:**
- Scratch: Full training on augmented data
- Pretrained: Test if pretraining reduces augmentation gains

## Training Pipeline

### Optimizer: SGD with Momentum

```python
optimizer = SGD(
    lr=0.01,           # Learning rate
    momentum=0.9,       # Momentum factor
    weight_decay=5e-4,  # L2 regularization
    nesterov=True       # Nesterov momentum
)
```

### Learning Rate Schedule: Cosine Annealing

- Smooth decay from initial LR to 0
- No manual milestone selection needed
- Formula: `lr(t) = lr_0 * 0.5 * (1 + cos(π * t / T))`

### Training Settings

**Proxy Model (search):**
- Epochs: 15
- Image size: 96×96
- Batch size: 64
- Mixed precision: Yes (if GPU available)

**ResNet-18 Scratch (final):**
- Epochs: 100-150
- Image size: 128-224
- Batch size: 64

**ResNet-18 Pretrained (final):**
- Epochs: 30-50
- Image size: 224
- Batch size: 32
- Freeze backbone: No (full fine-tuning)

## Evaluation Metrics

### Per-Batch Metrics
- Loss (Cross-Entropy)
- Accuracy

### Validation Metrics
- **Accuracy:** Overall classification accuracy
- **Macro Precision:** Average precision across classes
- **Macro Recall:** Average recall across classes
- **Macro F1:** Harmonic mean of precision & recall
  - Used as RL reward (handles class imbalance better)
- **Confusion Matrix:** Per-class performance

### Why Macro F1?

- **Balanced evaluation:** Equal weight to all classes
- **Robust to imbalance:** Prevents model from ignoring minority classes
- **Appropriate for small data:** When some classes may have few samples
- **RL reward:** Encourages policies that help all painting styles

## Implementation Features

- **Mixed Precision Training:** 2x speedup on modern GPUs
- **Early Stopping:** Prevents overfitting
- **Best Model Tracking:** Saves model with best validation F1
- **Learning Rate Scheduling:** Cosine annealing for smooth optimization
- **Gradient Clipping:** Available for RL training (value: 5.0)

## Tests Performed

- ProxyCNN forward pass verified
- ResNet-18 forward pass verified
- Model factory tested
- Training loop executed (10 epochs)
- Evaluation with confusion matrix verified
- Mixed precision compatibility checked

## Performance Expectations

### Proxy CNN (96×96, 15 epochs, 20 images/class)
- CPU: ~5-10 minutes
- GPU: ~30-60 seconds

### ResNet-18 (224×224, 100 epochs, full data)
- CPU: ~8-12 hours
- GPU: ~30-60 minutes

## Next Steps

**Stage 4:** Baselines
- Train proxy model with 6 augmentation strategies:
  1. None (resize + normalize only)
  2. Standard (random crop + hflip)
  3. Random augmentation
  4. RandAugment (N=2, M=9)
  5. AutoAugment (ImageNet policy)
  6. TrivialAugment
- Multiple seeds (3 minimum)
- All training subset sizes (10, 20, 50, full)

**Status:** Stage 3 Complete