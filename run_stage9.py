"""
Stage 9: Data Efficiency Study.

Evaluate how the best RL-discovered policy performs across different
training data sizes (10%, 20%, 50%, 100%) compared to baselines.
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


def train_with_policy(
    policy,
    subset_size,
    policy_name,
    seed,
    data_config,
    device,
    num_epochs=15
):
    """Train model with given policy and data size.
    
    Args:
        policy: Augmentation policy
        subset_size: '10pc', '20pc', '50pc', or 'full'
        policy_name: Name for logging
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
        'policy_name': policy_name,
        'subset_size': subset_size,
        'seed': seed,
        'num_train_samples': len(train_dataset_base),
        'best_val_f1': history['best_val_f1'],
        'final_val_f1': final_results['f1'],
        'final_val_acc': final_results['accuracy']
    }


def run_data_efficiency_study(
    best_policy,
    num_seeds=3,
    device=None
):
    """Run data efficiency study.
    
    Args:
        best_policy: Best policy from RL search
        num_seeds: Number of random seeds
        device: Device to use
    """
    print("\n" + "="*70)
    print("STAGE 9: DATA EFFICIENCY STUDY")
    print("="*70)
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nConfiguration:")
    print(f"  Device: {device}")
    print(f"  Dataset sizes: 10pc, 20pc, 50pc, full")
    print(f"  Seeds: {num_seeds}")
    print(f"  Policies: RL-best vs none (baseline)")
    
    # Load configuration
    project_root = Path(__file__).parent
    config_file = project_root / 'configs' / 'data.yaml'
    
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Define experiments
    subset_sizes = ['10pc', '20pc', '50pc', 'full']
    seeds = [42, 123, 456][:num_seeds]
    
    # Policies to compare
    policies_to_test = {
        'rl_best': best_policy,
        'none': Policy(sub_policies=[
            [('Identity', 0.0, 0), ('Identity', 0.0, 0)] for _ in range(5)
        ])  # No augmentation
    }
    
    total_experiments = len(subset_sizes) * len(policies_to_test) * num_seeds
    
    print(f"\nTotal experiments: {total_experiments}")
    print(f"Estimated time: {total_experiments * 5 / 60:.1f} hours\n")
    
    print("="*70 + "\n")
    
    # Run experiments
    results = []
    experiment_num = 0
    
    for subset_size in subset_sizes:
        for policy_name, policy in policies_to_test.items():
            for seed in seeds:
                experiment_num += 1
                
                print(f"[{experiment_num}/{total_experiments}] "
                      f"{policy_name:10s} | {subset_size:6s} | seed={seed} ... ", 
                      end='', flush=True)
                
                try:
                    result = train_with_policy(
                        policy, subset_size, policy_name, seed,
                        data_config, device
                    )
                    results.append(result)
                    print(f"F1={result['final_val_f1']:.4f}")
                    
                except Exception as e:
                    print(f"FAILED: {e}")
                    results.append({
                        'policy_name': policy_name,
                        'subset_size': subset_size,
                        'seed': seed,
                        'error': str(e)
                    })
    
    # Save results
    save_dir = project_root / 'results' / 'data_efficiency'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(save_dir / 'data_efficiency_results.csv', index=False)
    
    # Compute statistics
    stats_df = results_df.groupby(['policy_name', 'subset_size']).agg({
        'final_val_f1': ['mean', 'std'],
        'final_val_acc': ['mean', 'std'],
        'num_train_samples': 'first'
    }).reset_index()
    
    stats_df.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                        for col in stats_df.columns.values]
    
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70 + "\n")
    
    print("Validation F1 Score (mean +/- std):\n")
    
    pivot = stats_df.pivot(
        index='policy_name',
        columns='subset_size',
        values='final_val_f1_mean'
    )
    
    pivot_std = stats_df.pivot(
        index='policy_name',
        columns='subset_size',
        values='final_val_f1_std'
    )
    
    # Print table
    print("| Policy | " + " | ".join(pivot.columns) + " |")
    print("|" + "---|" * (len(pivot.columns) + 1))
    
    for policy in pivot.index:
        row = [policy]
        for col in pivot.columns:
            mean_val = pivot.loc[policy, col]
            std_val = pivot_std.loc[policy, col]
            row.append(f"{mean_val:.4f} +/- {std_val:.4f}")
        print("| " + " | ".join(row) + " |")
    
    print()
    
    # Calculate improvement
    print("Improvement of RL-best over none baseline:\n")
    
    for size in subset_sizes:
        if size in pivot.columns:
            rl_score = pivot.loc['rl_best', size]
            none_score = pivot.loc['none', size]
            improvement = ((rl_score - none_score) / none_score) * 100
            print(f"  {size:6s}: {improvement:+.1f}% ({none_score:.4f} -> {rl_score:.4f})")
    
    print()
    
    # Generate plots
    print("Generating plots...")
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    sns.set_style('whitegrid')
    
    # Plot learning curves
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x_labels = subset_sizes
    x_pos = range(len(x_labels))
    width = 0.35
    
    for i, policy_name in enumerate(['none', 'rl_best']):
        policy_data = stats_df[stats_df['policy_name'] == policy_name]
        policy_data = policy_data.set_index('subset_size')
        
        means = [policy_data.loc[s, 'final_val_f1_mean'] if s in policy_data.index else 0 
                 for s in x_labels]
        stds = [policy_data.loc[s, 'final_val_f1_std'] if s in policy_data.index else 0 
                for s in x_labels]
        
        offset = (i - 0.5) * width
        color = '#2ecc71' if policy_name == 'rl_best' else '#95a5a6'
        label = 'RL-discovered policy' if policy_name == 'rl_best' else 'No augmentation'
        
        ax.bar([p + offset for p in x_pos], means, width, yerr=stds,
               label=label, color=color, capsize=5, alpha=0.8)
    
    ax.set_xlabel('Training Dataset Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Validation F1 Score', fontsize=12, fontweight='bold')
    ax.set_title('Data Efficiency: RL Policy vs No Augmentation', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.legend(framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'data_efficiency.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved: {save_dir / 'data_efficiency.png'}")
    
    print("\n" + "="*70)
    print("DATA EFFICIENCY STUDY COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {save_dir}/")
    print("  - data_efficiency_results.csv")
    print("  - data_efficiency.png")
    print("="*70 + "\n")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Data efficiency study')
    parser.add_argument('--search-dir', type=str,
                       default='results/rl_search_full_10pc',
                       help='Directory with RL search results')
    parser.add_argument('--seeds', type=int, default=3,
                       help='Number of random seeds')
    parser.add_argument('--manual-policy', action='store_true',
                       help='Use manually specified policy')
    
    args = parser.parse_args()
    
    if args.manual_policy:
        print("Using example policy for testing...")
        
        # Example policy
        best_policy = Policy(sub_policies=[
            [('Rotate', 0.8, 5), ('Brightness', 0.6, 3)],
            [('TranslateX', 0.7, 4), ('Contrast', 0.5, 2)],
            [('ShearY', 0.9, 7), ('Color', 0.4, 1)],
            [('Cutout', 0.6, 3), ('Sharpness', 0.7, 4)],
            [('AutoContrast', 0.5, 2), ('Equalize', 0.8, 6)],
        ])
    else:
        # Load from search results
        print(f"Loading best policy from: {args.search_dir}")
        
        summary_file = Path(args.search_dir) / 'summary.json'
        if not summary_file.exists():
            print(f"ERROR: Summary file not found: {summary_file}")
            print("Use --manual-policy flag to test with example policy.")
            return
        
        with open(summary_file, 'r') as f:
            summary = json.load(f)
        
        print(f"Best policy F1: {summary['best_reward']:.4f}")
        
        # TODO: Parse policy from summary
        print("ERROR: Policy parsing not implemented yet.")
        print("Use --manual-policy flag to test with example policy.")
        return
    
    run_data_efficiency_study(
        best_policy=best_policy,
        num_seeds=args.seeds
    )


if __name__ == '__main__':
    main()
