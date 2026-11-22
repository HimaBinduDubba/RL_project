"""
Stage 8: Final Training with Best Policy.

Train ResNet-18 on full dataset with the best discovered policy from RL search.
This gives the final performance benchmark for comparison.
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import torch.nn as nn
import yaml
from torchvision import transforms

from child_model import get_model
from datasets import IndianPaintingsDataset
from train_eval import train_model, evaluate, get_optimizer, get_scheduler
from augmentations import Policy


def load_best_policy(search_results_dir):
    """Load the best policy from RL search results.
    
    Args:
        search_results_dir: Directory with RL search results
        
    Returns:
        Policy object, best_reward
    """
    results_dir = Path(search_results_dir)
    summary_file = results_dir / 'summary.json'
    
    if not summary_file.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_file}")
    
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    
    # Parse policy string back to Policy object
    # The policy string format is: "Policy(\n  Sub-policy 1:\n    Op(prob=X, mag=Y)\n..."
    # For now, we'll need to manually reconstruct or save policies in a better format
    
    best_reward = summary['best_reward']
    policy_str = summary['best_policy']
    
    print(f"Best policy from search (F1={best_reward:.4f}):")
    print(policy_str)
    print()
    
    # TODO: Parse policy_str to Policy object
    # For now, return None and require manual policy specification
    
    return None, best_reward


def create_policy_from_spec(sub_policies):
    """Create policy from specification.
    
    Args:
        sub_policies: List of 5 sub-policies, each with 2 (op, prob, mag) tuples
        
    Returns:
        Policy object
    """
    return Policy(sub_policies=sub_policies)


def run_final_training(
    policy,
    model_type='resnet18',
    num_epochs=200,
    device=None,
    save_dir=None
):
    """Run final training with best policy.
    
    Args:
        policy: Best augmentation policy
        model_type: Model architecture ('resnet18' or 'proxycnn')
        num_epochs: Number of training epochs
        device: Device to use (None = auto-detect)
        save_dir: Directory to save results
    """
    print("\n" + "="*70)
    print("STAGE 8: FINAL TRAINING WITH BEST POLICY")
    print("="*70)
    
    # Setup
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if save_dir is None:
        save_dir = Path(__file__).parent / 'results' / 'final_training'
    else:
        save_dir = Path(save_dir)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nConfiguration:")
    print(f"  Model: {model_type}")
    print(f"  Device: {device}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Policy: Best from RL search")
    
    # Load configuration
    project_root = Path(__file__).parent
    config_file = project_root / 'configs' / 'data.yaml'
    
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Create datasets
    print(f"\nLoading datasets...")
    splits_dir = project_root / 'data' / 'splits'
    
    train_file = splits_dir / 'train_subset_full.json'
    val_file = splits_dir / 'val.json'
    test_file = splits_dir / 'test.json'
    
    mean = data_config['normalization']['mean']
    std = data_config['normalization']['std']
    image_size = 224 if model_type == 'resnet18' else 96
    
    # Training transforms with best policy
    from augmentations import apply_policy_to_dataset
    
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
    
    # Create base datasets
    train_dataset_base = IndianPaintingsDataset(train_file, transform=train_base_transform)
    val_dataset = IndianPaintingsDataset(val_file, transform=val_transform)
    test_dataset = IndianPaintingsDataset(test_file, transform=val_transform)
    
    # Apply policy to training
    train_dataset = apply_policy_to_dataset(
        train_dataset_base,
        policy,
        apply_base_transforms=True
    )
    
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=64 if model_type == 'proxycnn' else 32,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=64 if model_type == 'proxycnn' else 32,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=64 if model_type == 'proxycnn' else 32,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == 'cuda')
    )
    
    # Create model
    print(f"\nInitializing {model_type}...")
    num_classes = data_config['num_classes']
    model = get_model(
        model_type=model_type,
        num_classes=num_classes,
        pretrained=(model_type == 'resnet18')
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    
    if model_type == 'resnet18':
        # Different learning rates for pretrained vs new layers
        optimizer = get_optimizer(
            model,
            optimizer_type='sgd',
            lr=0.001,
            momentum=0.9,
            weight_decay=1e-4,
            nesterov=True
        )
    else:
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
    
    print(f"\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70 + "\n")
    
    # Train
    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=num_epochs,
        device=device,
        use_amp=(device.type == 'cuda'),
        verbose=True
    )
    
    # Final evaluation on test set
    print(f"\n" + "="*70)
    print("FINAL EVALUATION ON TEST SET")
    print("="*70 + "\n")
    
    test_results = evaluate(
        model, test_loader, criterion, device,
        compute_confusion=True, num_classes=num_classes
    )
    
    print(f"Test Results:")
    print(f"  Accuracy: {test_results['accuracy']:.4f}")
    print(f"  F1 Score: {test_results['f1']:.4f}")
    print(f"  Precision: {test_results['precision']:.4f}")
    print(f"  Recall: {test_results['recall']:.4f}")
    
    # Save results
    results = {
        'model_type': model_type,
        'num_epochs': num_epochs,
        'num_params': num_params,
        'image_size': image_size,
        'history': {
            'train_acc': history['train_acc'],
            'val_acc': history['val_acc'],
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            'best_val_f1': history['best_val_f1']
        },
        'test_results': {
            'accuracy': test_results['accuracy'],
            'f1': test_results['f1'],
            'precision': test_results['precision'],
            'recall': test_results['recall']
        },
        'policy': str(policy)
    }
    
    with open(save_dir / 'final_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history,
        'test_results': test_results
    }, save_dir / 'final_model.pt')
    
    print(f"\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {save_dir}")
    print(f"  - final_results.json")
    print(f"  - final_model.pt")
    print("="*70 + "\n")
    
    return history, test_results


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Final training with best policy')
    parser.add_argument('--model', type=str, default='resnet18',
                       choices=['proxycnn', 'resnet18'],
                       help='Model architecture')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of training epochs')
    parser.add_argument('--search-dir', type=str,
                       default='results/rl_search_full_10pc',
                       help='Directory with RL search results')
    parser.add_argument('--manual-policy', action='store_true',
                       help='Manually specify policy instead of loading from search')
    
    args = parser.parse_args()
    
    if args.manual_policy:
        print("Manual policy specification required.")
        print("Edit run_stage8.py to add your policy, then run without --manual-policy")
        
        # Example policy specification:
        example_policy = create_policy_from_spec([
            [('Rotate', 0.8, 5), ('Brightness', 0.6, 3)],
            [('TranslateX', 0.7, 4), ('Contrast', 0.5, 2)],
            [('ShearY', 0.9, 7), ('Color', 0.4, 1)],
            [('Cutout', 0.6, 3), ('Sharpness', 0.7, 4)],
            [('AutoContrast', 0.5, 2), ('Equalize', 0.8, 6)],
        ])
        
        print("\nExample policy format:")
        print(example_policy)
        return
    
    # Load best policy from search
    try:
        policy, best_reward = load_best_policy(args.search_dir)
        
        if policy is None:
            print("ERROR: Could not parse policy from search results.")
            print("Use --manual-policy flag and edit the script to specify policy manually.")
            return
        
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print(f"\nMake sure RL search has completed and results are in: {args.search_dir}")
        return
    
    # Run final training
    run_final_training(
        policy=policy,
        model_type=args.model,
        num_epochs=args.epochs
    )


if __name__ == '__main__':
    main()
