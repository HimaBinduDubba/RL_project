"""
Stage 6: RL-Driven Augmentation Policy Search.

Run full RL search to discover optimal augmentation policies.
Uses LSTM controller trained with REINFORCE to maximize validation F1.
"""

import sys
import time
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import yaml
from torchvision import transforms

from rl_controller import LSTMController, REINFORCETrainer
from rl_search import PolicyEvaluator, RLSearchLoop
from search_space import get_search_space
from datasets import IndianPaintingsDataset
from augmentations import Policy


def load_config():
    """Load configuration."""
    project_root = Path(__file__).parent
    config_file = project_root / 'configs' / 'data.yaml'
    
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    return data_config


def create_datasets(data_config, subset_size='10pc'):
    """Create training and validation datasets.
    
    Args:
        data_config: Data configuration dictionary
        subset_size: Training subset size ('10pc', '20pc', '50pc', 'full')
        
    Returns:
        train_dataset, val_dataset
    """
    project_root = Path(__file__).parent
    splits_dir = project_root / 'data' / 'splits'
    
    train_file = splits_dir / f'train_subset_{subset_size}.json'
    val_file = splits_dir / 'val.json'
    
    # Get normalization parameters
    mean = data_config['normalization']['mean']
    std = data_config['normalization']['std']
    image_size = 96
    
    # Base transforms (resize + normalize, no augmentation yet)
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
    train_dataset = IndianPaintingsDataset(train_file, transform=train_base_transform)
    val_dataset = IndianPaintingsDataset(val_file, transform=val_transform)
    
    return train_dataset, val_dataset


def run_rl_search(
    search_space_type='full',
    subset_size='10pc',
    num_iterations=100,
    policies_per_iteration=8,
    num_epochs=15,
    save_every=10,
    device=None
):
    """Run the full RL search.
    
    Args:
        search_space_type: 'full' or 'art_safe'
        subset_size: Training data size ('10pc', '20pc', '50pc', 'full')
        num_iterations: Number of search iterations
        policies_per_iteration: Number of policies to evaluate per iteration
        num_epochs: Training epochs per policy evaluation
        save_every: Save checkpoint every N iterations
        device: Device to use (None = auto-detect)
    """
    print("\n" + "="*70)
    print("STAGE 6: RL-DRIVEN AUGMENTATION POLICY SEARCH")
    print("="*70)
    
    # Setup
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nConfiguration:")
    print(f"  Search space: {search_space_type}")
    print(f"  Training subset: {subset_size}")
    print(f"  Device: {device}")
    print(f"  Iterations: {num_iterations}")
    print(f"  Policies per iteration: {policies_per_iteration}")
    print(f"  Total policy evaluations: {num_iterations * policies_per_iteration}")
    print(f"  Epochs per policy: {num_epochs}")
    
    # Load configuration
    data_config = load_config()
    
    # Get search space
    op_names = get_search_space(search_space_type)
    num_operations = len(op_names)
    
    print(f"\nSearch space operations ({num_operations}):")
    for i, op in enumerate(op_names, 1):
        print(f"  {i:2d}. {op}")
    
    # Create datasets
    print(f"\nLoading datasets...")
    train_dataset, val_dataset = create_datasets(data_config, subset_size)
    
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    
    # Create controller
    print(f"\nInitializing LSTM controller...")
    controller = LSTMController(
        num_operations=num_operations,
        num_sub_policies=5,
        ops_per_sub_policy=2,
        hidden_size=128,
        num_layers=2,
        temperature=1.0
    ).to(device)
    
    print(f"  Parameters: {sum(p.numel() for p in controller.parameters()):,}")
    print(f"  Hidden size: 128")
    print(f"  LSTM layers: 2")
    
    # Create trainer
    print(f"\nInitializing REINFORCE trainer...")
    trainer = REINFORCETrainer(
        controller=controller,
        baseline_decay=0.95,
        entropy_weight=0.0001,
        lr=0.00035,
        clip_grad_norm=5.0
    )
    
    print(f"  Learning rate: 0.00035")
    print(f"  Baseline decay: 0.95")
    print(f"  Entropy weight: 0.0001")
    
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
    
    print(f"  Child model: ProxyCNN")
    print(f"  Training epochs: {num_epochs}")
    print(f"  Batch size: 64")
    print(f"  Learning rate: 0.01")
    print(f"  Mixed precision: {device.type == 'cuda'}")
    
    # Create save directory
    save_dir = Path(__file__).parent / 'results' / f'rl_search_{search_space_type}_{subset_size}'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nResults will be saved to: {save_dir}")
    
    # Create search loop
    print(f"\nInitializing RL search loop...")
    search_loop = RLSearchLoop(
        controller=controller,
        trainer=trainer,
        evaluator=evaluator,
        op_names=op_names,
        save_dir=save_dir
    )
    
    # Save configuration
    config_info = {
        'search_space_type': search_space_type,
        'subset_size': subset_size,
        'num_iterations': num_iterations,
        'policies_per_iteration': policies_per_iteration,
        'num_epochs': num_epochs,
        'device': str(device),
        'operations': op_names,
        'controller_params': {
            'num_operations': num_operations,
            'num_sub_policies': 5,
            'ops_per_sub_policy': 2,
            'hidden_size': 128,
            'num_layers': 2,
            'total_params': sum(p.numel() for p in controller.parameters())
        },
        'trainer_params': {
            'lr': 0.00035,
            'baseline_decay': 0.95,
            'entropy_weight': 0.0001,
            'clip_grad_norm': 5.0
        }
    }
    
    with open(save_dir / 'config.json', 'w') as f:
        json.dump(config_info, f, indent=2)
    
    print(f"\n" + "="*70)
    print("STARTING RL SEARCH")
    print("="*70)
    
    # Estimate time
    # Each policy takes ~5 min to train (15 epochs on CPU)
    # policies_per_iteration * 5 min = time per iteration
    # But we generate policies in parallel batches
    time_per_iteration = policies_per_iteration * 5  # minutes
    total_time_hours = (num_iterations * time_per_iteration) / 60
    
    print(f"\nEstimated time:")
    print(f"  Per iteration: ~{time_per_iteration} minutes")
    print(f"  Total: ~{total_time_hours:.1f} hours")
    print(f"\nThis is a long-running process. Progress will be saved every {save_every} iterations.")
    print("You can monitor progress by checking the results directory.\n")
    
    start_time = time.time()
    
    # Run search
    try:
        search_loop.run(
            num_iterations=num_iterations,
            policies_per_iteration=policies_per_iteration,
            save_every=save_every,
            verbose=True
        )
        
        total_time = time.time() - start_time
        
        print("\n" + "="*70)
        print("RL SEARCH COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"\nTotal time: {total_time/3600:.2f} hours")
        print(f"Best policy F1: {search_loop.best_reward:.4f}")
        print(f"\nResults saved to: {save_dir}")
        print("\nBest policy:")
        print(search_loop.best_policy)
        print("="*70 + "\n")
        
        # Save final summary
        summary = {
            'total_time_seconds': total_time,
            'total_time_hours': total_time / 3600,
            'num_iterations': num_iterations,
            'total_policies_evaluated': num_iterations * policies_per_iteration,
            'best_reward': search_loop.best_reward,
            'best_policy': str(search_loop.best_policy),
            'search_space_type': search_space_type,
            'subset_size': subset_size
        }
        
        with open(save_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Summary saved to: {save_dir / 'summary.json'}\n")
        
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("SEARCH INTERRUPTED BY USER")
        print("="*70)
        print(f"\nProgress saved to: {save_dir}")
        if search_loop.best_policy is not None:
            print(f"Best policy so far (F1={search_loop.best_reward:.4f}):")
            print(search_loop.best_policy)
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        print(f"\nPartial results saved to: {save_dir}\n")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run RL augmentation policy search')
    parser.add_argument('--space', type=str, default='full',
                       choices=['full', 'art_safe'],
                       help='Search space type')
    parser.add_argument('--subset', type=str, default='10pc',
                       choices=['10pc', '20pc', '50pc', 'full'],
                       help='Training subset size')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of search iterations')
    parser.add_argument('--policies', type=int, default=8,
                       help='Policies per iteration')
    parser.add_argument('--epochs', type=int, default=15,
                       help='Training epochs per policy')
    parser.add_argument('--save-every', type=int, default=10,
                       help='Save checkpoint every N iterations')
    
    args = parser.parse_args()
    
    run_rl_search(
        search_space_type=args.space,
        subset_size=args.subset,
        num_iterations=args.iterations,
        policies_per_iteration=args.policies,
        num_epochs=args.epochs,
        save_every=args.save_every
    )


if __name__ == '__main__':
    main()
