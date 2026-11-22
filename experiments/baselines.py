"""
Stage 4: Baseline augmentation strategies.
Train proxy model with 6 different augmentation methods.
"""

import sys
import time
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import torch
import torch.nn as nn
import yaml
from torchvision import transforms

from child_model import ProxyCNN, get_model
from datasets import IndianPaintingsDataset, get_dataloader
from train_eval import train_model, get_optimizer, get_scheduler, evaluate
from augmentations import Policy, create_identity_policy, get_all_operations
from augmentations import apply_operation


def set_seeds(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================================
# AUGMENTATION STRATEGIES
# ============================================================================

class NoAugmentation:
    """No augmentation - just resize and normalize."""
    def __init__(self):
        self.name = "none"
    
    def __call__(self, img):
        return img


class StandardAugmentation:
    """Standard augmentation: random resized crop + horizontal flip."""
    def __init__(self, image_size=96):
        self.name = "standard"
        self.image_size = image_size
        # Random resized crop with scale 0.7-1.0
        self.crop = transforms.RandomResizedCrop(
            image_size,
            scale=(0.7, 1.0),
            ratio=(0.9, 1.1)
        )
        self.hflip = transforms.RandomHorizontalFlip(p=0.5)
    
    def __call__(self, img):
        img = self.crop(img)
        img = self.hflip(img)
        return img


class RandomAugmentation:
    """Random augmentation: random ops with random magnitudes."""
    def __init__(self, num_ops=2):
        self.name = "random"
        self.num_ops = num_ops
        self.all_ops = get_all_operations()
    
    def __call__(self, img):
        for _ in range(self.num_ops):
            op_name = random.choice(self.all_ops)
            prob = random.uniform(0.3, 0.8)
            mag = random.randint(0, 9)
            img = apply_operation(img, op_name, prob, mag)
        return img


class RandAugment:
    """RandAugment: N random operations with magnitude M.
    
    Reference: https://arxiv.org/abs/1909.13719
    """
    def __init__(self, N=2, M=9):
        self.name = f"randaugment_N{N}_M{M}"
        self.N = N
        self.M = M
        # Exclude Identity and some ops
        self.ops = [op for op in get_all_operations() 
                   if op not in ['Identity', 'HorizontalFlip']]
    
    def __call__(self, img):
        ops_to_apply = random.choices(self.ops, k=self.N)
        for op_name in ops_to_apply:
            # Apply with 100% probability but use magnitude M
            img = apply_operation(img, op_name, probability=1.0, magnitude_level=self.M)
        
        # Random horizontal flip
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
        return img


class AutoAugment:
    """AutoAugment: Pre-defined policy from ImageNet.
    
    Simplified version - uses a hand-crafted policy similar to AutoAugment.
    """
    def __init__(self):
        self.name = "autoaugment"
        # Define some sub-policies (simplified ImageNet policy)
        self.sub_policies = [
            [('Equalize', 0.8, 1), ('ShearY', 0.8, 4)],
            [('Color', 0.4, 9), ('Equalize', 0.6, 3)],
            [('Color', 0.4, 1), ('Rotate', 0.6, 8)],
            [('Solarize', 0.8, 3), ('Equalize', 0.4, 7)],
            [('Brightness', 0.4, 3), ('Contrast', 0.6, 4)],
        ]
    
    def __call__(self, img):
        # Choose one sub-policy randomly
        sub_policy = random.choice(self.sub_policies)
        for op_name, prob, mag in sub_policy:
            if random.random() < prob:
                img = apply_operation(img, op_name, probability=1.0, magnitude_level=mag)
        return img


class TrivialAugment:
    """TrivialAugment: One random op with random magnitude.
    
    Reference: https://arxiv.org/abs/2103.10158
    """
    def __init__(self):
        self.name = "trivialaugment"
        self.ops = [op for op in get_all_operations() 
                   if op not in ['Identity']]
    
    def __call__(self, img):
        # Pick one random operation
        op_name = random.choice(self.ops)
        # Pick random magnitude
        mag = random.randint(0, 9)
        # Apply with 100% probability
        img = apply_operation(img, op_name, probability=1.0, magnitude_level=mag)
        return img


def get_augmentation_strategy(strategy_name):
    """Factory function to get augmentation strategy.
    
    Args:
        strategy_name: One of 'none', 'standard', 'random', 'randaugment', 
                      'autoaugment', 'trivialaugment'
    
    Returns:
        Augmentation callable
    """
    if strategy_name == 'none':
        return NoAugmentation()
    elif strategy_name == 'standard':
        return StandardAugmentation()
    elif strategy_name == 'random':
        return RandomAugmentation(num_ops=2)
    elif strategy_name == 'randaugment':
        return RandAugment(N=2, M=9)
    elif strategy_name == 'autoaugment':
        return AutoAugment()
    elif strategy_name == 'trivialaugment':
        return TrivialAugment()
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")


# ============================================================================
# TRAINING EXPERIMENT
# ============================================================================

def run_baseline_experiment(strategy_name, subset_size, seed, config):
    """Run one baseline experiment.
    
    Args:
        strategy_name: Name of augmentation strategy
        subset_size: Training subset size ('10pc', '20pc', '50pc', 'full')
        seed: Random seed
        config: Configuration dictionary
        
    Returns:
        Dictionary with results
    """
    set_seeds(seed)
    
    # Paths
    project_root = Path(__file__).parent.parent
    splits_dir = project_root / 'data' / 'splits'
    
    train_file = splits_dir / f'train_subset_{subset_size}.json'
    val_file = splits_dir / 'val.json'
    
    # Get augmentation strategy
    aug_strategy = get_augmentation_strategy(strategy_name)
    
    # Load data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create transforms
    mean = config['mean']
    std = config['std']
    image_size = config['image_size']
    
    # Train transforms with augmentation
    if strategy_name == 'none':
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Force square resize
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    elif strategy_name == 'standard':
        # Standard handles its own crop
        train_transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.2)),  # Slightly larger for crop
            aug_strategy,
            transforms.Resize(image_size),  # Ensure final size
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    else:
        # Other augmentations
        train_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.Lambda(lambda img: aug_strategy(img)),
            transforms.RandomCrop(image_size, padding=int(image_size * 0.125)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    
    # Val transforms
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),  # Force square resize
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Create datasets
    train_dataset = IndianPaintingsDataset(train_file, transform=train_transform)
    val_dataset = IndianPaintingsDataset(val_file, transform=val_transform)
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
    
    # Create model
    num_classes = config['num_classes']
    model = ProxyCNN(num_classes=num_classes).to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(
        model,
        optimizer_type='sgd',
        lr=config['lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay'],
        nesterov=True
    )
    scheduler = get_scheduler(
        optimizer,
        scheduler_type='cosine',
        num_epochs=config['num_epochs']
    )
    
    # Train
    start_time = time.time()
    
    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=config['num_epochs'],
        device=device,
        use_amp=(device.type == 'cuda'),
        verbose=False
    )
    
    train_time = time.time() - start_time
    
    # Final evaluation
    final_results = evaluate(
        model, val_loader, criterion, device,
        compute_confusion=False, num_classes=num_classes
    )
    
    # Prepare results
    results = {
        'strategy': strategy_name,
        'subset_size': subset_size,
        'seed': seed,
        'train_time': train_time,
        'best_val_f1': history['best_val_f1'],
        'final_train_acc': history['train_acc'][-1],
        'final_val_acc': final_results['accuracy'],
        'final_val_f1': final_results['f1'],
        'final_val_precision': final_results['precision'],
        'final_val_recall': final_results['recall'],
        'num_train_samples': len(train_dataset),
        'num_epochs': config['num_epochs'],
    }
    
    return results


# ============================================================================
# MAIN RUNNER
# ============================================================================

def run_all_baselines(config, results_file):
    """Run all baseline experiments.
    
    Args:
        config: Configuration dictionary
        results_file: Path to save results CSV
    """
    strategies = ['none', 'standard', 'random', 'randaugment', 'autoaugment', 'trivialaugment']
    subset_sizes = ['10pc', '20pc', '50pc', 'full']
    seeds = config['seeds']
    
    total_experiments = len(strategies) * len(subset_sizes) * len(seeds)
    
    print(f"\n{'='*80}")
    print("RUNNING BASELINE EXPERIMENTS")
    print(f"{'='*80}")
    print(f"\nStrategies: {len(strategies)}")
    print(f"Subset sizes: {len(subset_sizes)}")
    print(f"Seeds: {len(seeds)}")
    print(f"Total experiments: {total_experiments}")
    print(f"\nDevice: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"Estimated time: {total_experiments * 1:.0f}-{total_experiments * 3:.0f} minutes\n")
    
    all_results = []
    completed = 0
    
    for strategy in strategies:
        for subset_size in subset_sizes:
            for seed in seeds:
                completed += 1
                
                print(f"[{completed}/{total_experiments}] "
                      f"{strategy:15s} | {subset_size:6s} | seed={seed} ... ", end='', flush=True)
                
                try:
                    start = time.time()
                    result = run_baseline_experiment(strategy, subset_size, seed, config)
                    elapsed = time.time() - start
                    
                    all_results.append(result)
                    
                    print(f"val_f1={result['final_val_f1']:.4f} ({elapsed:.1f}s)")
                    
                    # Save intermediate results
                    if completed % 6 == 0:  # Save every 6 experiments
                        df = pd.DataFrame(all_results)
                        df.to_csv(results_file, index=False)
                
                except Exception as e:
                    print(f"FAILED: {e}")
                    # Log failure but continue
                    all_results.append({
                        'strategy': strategy,
                        'subset_size': subset_size,
                        'seed': seed,
                        'error': str(e)
                    })
    
    # Save final results
    df = pd.DataFrame(all_results)
    df.to_csv(results_file, index=False)
    
    print(f"\n{'='*80}")
    print(f"BASELINE EXPERIMENTS COMPLETE")
    print(f"{'='*80}")
    print(f"\nResults saved to: {results_file}")
    print(f"Total experiments: {len(all_results)}")
    print(f"Successful: {len([r for r in all_results if 'error' not in r])}")
    print(f"Failed: {len([r for r in all_results if 'error' in r])}")
    
    return df


if __name__ == '__main__':
    # Load configuration
    project_root = Path(__file__).parent.parent
    config_file = project_root / 'configs' / 'data.yaml'
    
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Experiment configuration
    config = {
        'num_classes': data_config['num_classes'],
        'mean': data_config['normalization']['mean'],
        'std': data_config['normalization']['std'],
        'image_size': 96,
        'batch_size': 64,
        'num_epochs': 15,
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 5e-4,
        'seeds': [42, 123, 456]
    }
    
    # Results file
    results_dir = project_root / 'results'
    results_dir.mkdir(exist_ok=True)
    results_file = results_dir / 'baselines.csv'
    
    # Run all experiments
    df = run_all_baselines(config, results_file)
    
    print(f"\n✓ Baseline experiments complete!")
    print(f"\nNext: Analyze results and generate report")
