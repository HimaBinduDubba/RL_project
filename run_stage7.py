"""
Stage 7: Random Search Control.

Random policy search as a control/baseline to compare against RL search.
Samples policies uniformly at random (no learning) to establish whether
the RL controller provides value beyond random exploration.
"""

import sys
import time
import json
import random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import yaml
import numpy as np
from torchvision import transforms

from search_space import get_search_space
from augmentations import Policy
from datasets import IndianPaintingsDataset
from rl_search import PolicyEvaluator


def set_seeds(seed=42):
    """Set all random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def sample_random_policy(op_names, num_sub_policies=5, ops_per_sub_policy=2):
    """Sample a random augmentation policy.
    
    Args:
        op_names: List of operation names
        num_sub_policies: Number of sub-policies
        ops_per_sub_policy: Operations per sub-policy
        
    Returns:
        Policy object
    """
    sub_policies = []
    
    for _ in range(num_sub_policies):
        sub_policy = []
        for _ in range(ops_per_sub_policy):
            op_name = random.choice(op_names)
            prob = random.randint(0, 10) / 10.0  # 0.0 to 1.0
            mag = random.randint(0, 9)  # 0 to 9
            sub_policy.append((op_name, prob, mag))
        sub_policies.append(sub_policy)
    
    return Policy(sub_policies=sub_policies)


def run_random_search(
    search_space_type='full',
    subset_size='10pc',
    num_policies=800,
    num_epochs=15,
    save_every=50,
    device=None,
    seed=42
):
    """Run random policy search.
    
    Args:
        search_space_type: 'full' or 'art_safe'
        subset_size: Training data size ('10pc', '20pc', '50pc', 'full')
        num_policies: Total number of random policies to evaluate
        num_epochs: Training epochs per policy evaluation
        save_every: Save checkpoint every N policies
        device: Device to use (None = auto-detect)
        seed: Random seed for reproducibility
    """
    print("\n" + "="*70)
    print("STAGE 7: RANDOM SEARCH CONTROL")
    print("="*70)
    
    # Setup
    set_seeds(seed)
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nConfiguration:")
    print(f"  Search space: {search_space_type}")
    print(f"  Training subset: {subset_size}")
    print(f"  Device: {device}")
    print(f"  Total policies: {num_policies}")
    print(f"  Epochs per policy: {num_epochs}")
    print(f"  Random seed: {seed}")
    
    # Load configuration
    project_root = Path(__file__).parent
    config_file = project_root / 'configs' / 'data.yaml'
    
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Get search space
    op_names = get_search_space(search_space_type)
    num_operations = len(op_names)
    
    print(f"\nSearch space operations ({num_operations}):")
    for i, op in enumerate(op_names, 1):
        print(f"  {i:2d}. {op}")
    
    # Create datasets
    print(f"\nLoading datasets...")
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
    
    train_dataset = IndianPaintingsDataset(train_file, transform=train_base_transform)
    val_dataset = IndianPaintingsDataset(val_file, transform=val_transform)
    
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    
    # Create policy evaluator
    print(f"\nInitializing policy evaluator...")
    evaluator = PolicyEvaluator(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        num_classes=data_config['num_classes'],
        device=device,
        num_epochs=num_epochs,
        batch_size=64,
        lr=0.01,
        use_amp=(device.type == 'cuda')
    )
    
    # Create save directory
    save_dir = project_root / 'results' / f'random_search_{search_space_type}_{subset_size}'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nResults will be saved to: {save_dir}")
    
    # Save configuration
    config_info = {
        'search_type': 'random',
        'search_space_type': search_space_type,
        'subset_size': subset_size,
        'num_policies': num_policies,
        'num_epochs': num_epochs,
        'device': str(device),
        'seed': seed,
        'operations': op_names,
        'num_operations': num_operations
    }
    
    with open(save_dir / 'config.json', 'w') as f:
        json.dump(config_info, f, indent=2)
    
    print(f"\n" + "="*70)
    print("STARTING RANDOM SEARCH")
    print("="*70)
    
    # Estimate time
    time_per_policy = 5  # minutes
    total_time_hours = (num_policies * time_per_policy) / 60
    
    print(f"\nEstimated time:")
    print(f"  Per policy: ~{time_per_policy} minutes")
    print(f"  Total: ~{total_time_hours:.1f} hours")
    print(f"\nProgress will be saved every {save_every} policies.\n")
    
    start_time = time.time()
    
    # Storage for results
    results = {
        'policies': [],
        'rewards': [],
        'best_policy': None,
        'best_reward': -float('inf')
    }
    
    # Run random search
    try:
        for i in range(1, num_policies + 1):
            policy_start = time.time()
            
            # Sample random policy
            policy = sample_random_policy(op_names)
            
            # Evaluate policy
            print(f"\n[{i}/{num_policies}] Evaluating random policy...", flush=True)
            eval_result = evaluator.evaluate_policy(policy, verbose=False)
            
            reward = eval_result['val_f1']
            policy_time = time.time() - policy_start
            
            # Store results
            results['policies'].append(str(policy))
            results['rewards'].append(reward)
            
            # Track best
            if reward > results['best_reward']:
                results['best_reward'] = reward
                results['best_policy'] = str(policy)
                print(f"  [NEW BEST] F1={reward:.4f}")
            else:
                print(f"  F1={reward:.4f} (best: {results['best_reward']:.4f})")
            
            print(f"  Time: {policy_time:.1f}s")
            
            # Save checkpoint
            if i % save_every == 0 or i == num_policies:
                checkpoint = {
                    'num_evaluated': i,
                    'policies': results['policies'],
                    'rewards': results['rewards'],
                    'best_policy': results['best_policy'],
                    'best_reward': results['best_reward'],
                    'elapsed_time': time.time() - start_time
                }
                
                checkpoint_file = save_dir / f'checkpoint_{i}.json'
                with open(checkpoint_file, 'w') as f:
                    json.dump(checkpoint, f, indent=2)
                
                print(f"  [Checkpoint saved: {i}/{num_policies} policies]")
        
        total_time = time.time() - start_time
        
        print("\n" + "="*70)
        print("RANDOM SEARCH COMPLETED")
        print("="*70)
        print(f"\nTotal time: {total_time/3600:.2f} hours")
        print(f"Total policies evaluated: {num_policies}")
        print(f"Best policy F1: {results['best_reward']:.4f}")
        print(f"\nBest policy:")
        print(results['best_policy'])
        print("="*70 + "\n")
        
        # Save final summary
        summary = {
            'search_type': 'random',
            'total_time_seconds': total_time,
            'total_time_hours': total_time / 3600,
            'num_policies_evaluated': num_policies,
            'best_reward': results['best_reward'],
            'best_policy': results['best_policy'],
            'mean_reward': np.mean(results['rewards']),
            'std_reward': np.std(results['rewards']),
            'min_reward': np.min(results['rewards']),
            'max_reward': np.max(results['rewards']),
            'search_space_type': search_space_type,
            'subset_size': subset_size,
            'seed': seed
        }
        
        with open(save_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Summary saved to: {save_dir / 'summary.json'}")
        
        # Statistics
        print(f"\nRandom Search Statistics:")
        print(f"  Mean reward: {summary['mean_reward']:.4f} +/- {summary['std_reward']:.4f}")
        print(f"  Range: [{summary['min_reward']:.4f}, {summary['max_reward']:.4f}]")
        print(f"  Best reward: {summary['best_reward']:.4f}\n")
        
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("SEARCH INTERRUPTED BY USER")
        print("="*70)
        print(f"\nProgress saved to: {save_dir}")
        print(f"Policies evaluated: {len(results['rewards'])}/{num_policies}")
        if results['best_policy'] is not None:
            print(f"Best policy so far (F1={results['best_reward']:.4f}):")
            print(results['best_policy'])
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        print(f"\nPartial results saved to: {save_dir}\n")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run random augmentation policy search')
    parser.add_argument('--space', type=str, default='full',
                       choices=['full', 'art_safe'],
                       help='Search space type')
    parser.add_argument('--subset', type=str, default='10pc',
                       choices=['10pc', '20pc', '50pc', 'full'],
                       help='Training subset size')
    parser.add_argument('--num-policies', type=int, default=800,
                       help='Total number of random policies to evaluate')
    parser.add_argument('--epochs', type=int, default=15,
                       help='Training epochs per policy')
    parser.add_argument('--save-every', type=int, default=50,
                       help='Save checkpoint every N policies')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    run_random_search(
        search_space_type=args.space,
        subset_size=args.subset,
        num_policies=args.num_policies,
        num_epochs=args.epochs,
        save_every=args.save_every,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
