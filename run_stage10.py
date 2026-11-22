"""
Stage 10: Ablation Studies.

Systematic ablation studies to understand what makes policies effective:
1. Full search space vs art-safe search space
2. Number of sub-policies (3, 5, 7)
3. Operations per sub-policy (1, 2, 3)
4. Effect of specific operation categories
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import yaml
import pandas as pd
import numpy as np
from torchvision import transforms

from child_model import ProxyCNN
from datasets import IndianPaintingsDataset
from train_eval import train_model, evaluate, get_optimizer, get_scheduler
from augmentations import Policy, apply_policy_to_dataset
from search_space import FULL_SEARCH_SPACE, ART_SAFE_SEARCH_SPACE


def create_ablation_policy(operations, num_sub_policies=5, ops_per_sub_policy=2, seed=42):
    """Create a policy from specific operations.
    
    Args:
        operations: List of operation names to use
        num_sub_policies: Number of sub-policies
        ops_per_sub_policy: Operations per sub-policy
        seed: Random seed
        
    Returns:
        Policy object
    """
    import random
    random.seed(seed)
    
    sub_policies = []
    for _ in range(num_sub_policies):
        sub_policy = []
        for _ in range(ops_per_sub_policy):
            op = random.choice(operations)
            prob = random.randint(4, 9) / 10.0  # 0.4 to 0.9
            mag = random.randint(2, 7)  # 2 to 7
            sub_policy.append((op, prob, mag))
        sub_policies.append(sub_policy)
    
    return Policy(sub_policies=sub_policies)


def train_with_ablation(
    policy,
    ablation_name,
    subset_size,
    seed,
    data_config,
    device,
    num_epochs=15
):
    """Train model with ablation policy.
    
    Args:
        policy: Augmentation policy
        ablation_name: Name for logging
        subset_size: Training data size
        seed: Random seed
        data_config: Data configuration
        device: Device to train on
        num_epochs: Number of epochs
        
    Returns:
        Dictionary with results
    """
    # Set seeds
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Load datasets
    project_root = Path(__file__).parent
    splits_dir = project_root / 'data' / 'splits'
    
    train_file = splits_dir / f'train_subset_{subset_size}.json'
    val_file = splits_dir / 'val.json'
    
    mean = data_config['normalization']['mean']
    std = data_config['normalization']['std']
    image_size = 96
    
    train_base_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Create datasets
    train_dataset_base = IndianPaintingsDataset(train_file, transform=train_base_transform)
    val_dataset = IndianPaintingsDataset(val_file, transform=val_transform)
    
    # Apply policy
    train_dataset = apply_policy_to_dataset(
        train_dataset_base,
        policy,
        apply_base_transforms=True
    )
    
    # Dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
    
    # Create model
    model = ProxyCNN(num_classes=data_config['num_classes']).to(device)
    
    # Training
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = get_optimizer(
        model,
        optimizer_type='sgd',
        lr=0.01,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True
    )
    scheduler = get_scheduler(
        optimizer,
        scheduler_type='cosine',
        num_epochs=num_epochs
    )
    
    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=num_epochs,
        device=device,
        use_amp=(device.type == 'cuda'),
        verbose=False
    )
    
    # Final evaluation
    final_results = evaluate(
        model, val_loader, criterion, device,
        compute_confusion=False, num_classes=data_config['num_classes']
    )
    
    return {
        'ablation_name': ablation_name,
        'subset_size': subset_size,
        'seed': seed,
        'best_val_f1': history['best_val_f1'],
        'final_val_f1': final_results['f1'],
        'final_val_acc': final_results['accuracy']
    }


def run_search_space_ablation(data_config, device, subset_size='10pc', num_seeds=3):
    """Ablation 1: Full vs Art-Safe search space."""
    print("\n" + "="*70)
    print("ABLATION 1: SEARCH SPACE (FULL vs ART-SAFE)")
    print("="*70 + "\n")
    
    results = []
    seeds = [42, 123, 456][:num_seeds]
    
    ablations = [
        ('full_space', FULL_SEARCH_SPACE),
        ('art_safe_space', ART_SAFE_SEARCH_SPACE)
    ]
    
    for ablation_name, operations in ablations:
        for seed in seeds:
            print(f"[{ablation_name:20s}] seed={seed} ... ", end='', flush=True)
            
            policy = create_ablation_policy(operations, seed=seed)
            
            result = train_with_ablation(
                policy, ablation_name, subset_size, seed,
                data_config, device
            )
            results.append(result)
            
            print(f"F1={result['final_val_f1']:.4f}")
    
    return results


def run_num_subpolicies_ablation(data_config, device, subset_size='10pc', num_seeds=3):
    """Ablation 2: Number of sub-policies (3, 5, 7)."""
    print("\n" + "="*70)
    print("ABLATION 2: NUMBER OF SUB-POLICIES (3, 5, 7)")
    print("="*70 + "\n")
    
    results = []
    seeds = [42, 123, 456][:num_seeds]
    
    for num_subs in [3, 5, 7]:
        for seed in seeds:
            ablation_name = f'subpolicies_{num_subs}'
            print(f"[{ablation_name:20s}] seed={seed} ... ", end='', flush=True)
            
            policy = create_ablation_policy(
                FULL_SEARCH_SPACE,
                num_sub_policies=num_subs,
                ops_per_sub_policy=2,
                seed=seed
            )
            
            result = train_with_ablation(
                policy, ablation_name, subset_size, seed,
                data_config, device
            )
            results.append(result)
            
            print(f"F1={result['final_val_f1']:.4f}")
    
    return results


def run_ops_per_subpolicy_ablation(data_config, device, subset_size='10pc', num_seeds=3):
    """Ablation 3: Operations per sub-policy (1, 2, 3)."""
    print("\n" + "="*70)
    print("ABLATION 3: OPERATIONS PER SUB-POLICY (1, 2, 3)")
    print("="*70 + "\n")
    
    results = []
    seeds = [42, 123, 456][:num_seeds]
    
    for num_ops in [1, 2, 3]:
        for seed in seeds:
            ablation_name = f'ops_per_sub_{num_ops}'
            print(f"[{ablation_name:20s}] seed={seed} ... ", end='', flush=True)
            
            policy = create_ablation_policy(
                FULL_SEARCH_SPACE,
                num_sub_policies=5,
                ops_per_sub_policy=num_ops,
                seed=seed
            )
            
            result = train_with_ablation(
                policy, ablation_name, subset_size, seed,
                data_config, device
            )
            results.append(result)
            
            print(f"F1={result['final_val_f1']:.4f}")
    
    return results


def run_operation_category_ablation(data_config, device, subset_size='10pc', num_seeds=3):
    """Ablation 4: Effect of operation categories."""
    print("\n" + "="*70)
    print("ABLATION 4: OPERATION CATEGORIES")
    print("="*70 + "\n")
    
    results = []
    seeds = [42, 123, 456][:num_seeds]
    
    # Define categories
    geometric_ops = ['ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate', 'HorizontalFlip', 'Cutout']
    color_ops = ['Brightness', 'Contrast', 'Color', 'Sharpness', 'Posterize', 'Solarize', 
                 'AutoContrast', 'Equalize', 'Invert']
    
    ablations = [
        ('geometric_only', geometric_ops),
        ('color_only', color_ops),
        ('both', FULL_SEARCH_SPACE)
    ]
    
    for ablation_name, operations in ablations:
        for seed in seeds:
            print(f"[{ablation_name:20s}] seed={seed} ... ", end='', flush=True)
            
            policy = create_ablation_policy(operations, seed=seed)
            
            result = train_with_ablation(
                policy, ablation_name, subset_size, seed,
                data_config, device
            )
            results.append(result)
            
            print(f"F1={result['final_val_f1']:.4f}")
    
    return results


def analyze_ablation_results(all_results, save_dir):
    """Analyze and visualize ablation results."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    df = pd.DataFrame(all_results)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save raw results
    df.to_csv(save_dir / 'ablation_results.csv', index=False)
    
    # Compute statistics
    stats = df.groupby('ablation_name').agg({
        'final_val_f1': ['mean', 'std', 'count']
    }).reset_index()
    
    stats.columns = ['ablation_name', 'f1_mean', 'f1_std', 'count']
    stats = stats.sort_values('f1_mean', ascending=False)
    
    print("\n" + "="*70)
    print("ABLATION STUDY RESULTS")
    print("="*70 + "\n")
    
    print("Results (sorted by F1 score):\n")
    print("| Ablation | F1 Score | Std | Runs |")
    print("|----------|----------|-----|------|")
    for _, row in stats.iterrows():
        print(f"| {row['ablation_name']:20s} | {row['f1_mean']:.4f} | "
              f"{row['f1_std']:.4f} | {int(row['count']):2d} |")
    
    print()
    
    # Plot results
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x_pos = range(len(stats))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(stats)))
    
    bars = ax.barh(x_pos, stats['f1_mean'], xerr=stats['f1_std'],
                   color=colors, alpha=0.8, capsize=5)
    
    ax.set_yticks(x_pos)
    ax.set_yticklabels(stats['ablation_name'])
    ax.set_xlabel('Validation F1 Score', fontsize=12, fontweight='bold')
    ax.set_title('Ablation Study Results', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, mean_val) in enumerate(zip(bars, stats['f1_mean'])):
        ax.text(mean_val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{mean_val:.4f}',
                ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'ablation_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Results saved to: {save_dir}/")
    print(f"  - ablation_results.csv")
    print(f"  - ablation_results.png")
    
    return stats


def run_all_ablations(subset_size='10pc', num_seeds=3, device=None):
    """Run all ablation studies."""
    print("\n" + "="*70)
    print("STAGE 10: ABLATION STUDIES")
    print("="*70)
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nConfiguration:")
    print(f"  Device: {device}")
    print(f"  Dataset size: {subset_size}")
    print(f"  Seeds: {num_seeds}")
    
    # Load configuration
    project_root = Path(__file__).parent
    config_file = project_root / 'configs' / 'data.yaml'
    
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Count total experiments
    total_experiments = (
        2 * num_seeds +  # Search space
        3 * num_seeds +  # Num sub-policies
        3 * num_seeds +  # Ops per sub-policy
        3 * num_seeds    # Operation categories
    )
    
    print(f"  Total experiments: {total_experiments}")
    print(f"  Estimated time: {total_experiments * 5 / 60:.1f} hours\n")
    print("="*70)
    
    all_results = []
    
    # Run ablations
    try:
        results = run_search_space_ablation(data_config, device, subset_size, num_seeds)
        all_results.extend(results)
        
        results = run_num_subpolicies_ablation(data_config, device, subset_size, num_seeds)
        all_results.extend(results)
        
        results = run_ops_per_subpolicy_ablation(data_config, device, subset_size, num_seeds)
        all_results.extend(results)
        
        results = run_operation_category_ablation(data_config, device, subset_size, num_seeds)
        all_results.extend(results)
        
        # Analyze results
        save_dir = project_root / 'results' / 'ablations'
        stats = analyze_ablation_results(all_results, save_dir)
        
        print("\n" + "="*70)
        print("ABLATION STUDIES COMPLETE")
        print("="*70)
        print(f"\nKey Findings:")
        print(f"  Best configuration: {stats.iloc[0]['ablation_name']}")
        print(f"  Best F1 score: {stats.iloc[0]['f1_mean']:.4f}")
        print("="*70 + "\n")
        
    except KeyboardInterrupt:
        print("\n\nAblation studies interrupted by user.")
        if all_results:
            save_dir = project_root / 'results' / 'ablations'
            analyze_ablation_results(all_results, save_dir)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run ablation studies')
    parser.add_argument('--subset', type=str, default='10pc',
                       choices=['10pc', '20pc', '50pc', 'full'],
                       help='Training subset size')
    parser.add_argument('--seeds', type=int, default=3,
                       help='Number of random seeds')
    
    args = parser.parse_args()
    
    run_all_ablations(
        subset_size=args.subset,
        num_seeds=args.seeds
    )


if __name__ == '__main__':
    main()
