"""
Quick RL Search - Optimized for faster execution
20 iterations instead of 100 for demonstration
"""

import sys
import time
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import yaml
import random
import numpy as np
from torchvision import transforms

from rl_controller import LSTMController, REINFORCETrainer
from rl_search import PolicyEvaluator
from search_space import get_search_space
from datasets import IndianPaintingsDataset
from augmentations import Policy


def set_seeds(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def load_config():
    """Load configuration."""
    project_root = Path(__file__).parent
    config_file = project_root / 'configs' / 'data.yaml'
    
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    return data_config


def create_datasets(data_config, subset_size='10pc'):
    """Create training and validation datasets."""
    project_root = Path(__file__).parent
    splits_dir = project_root / 'data' / 'splits'
    
    train_file = splits_dir / f'train_subset_{subset_size}.json'
    val_file = splits_dir / 'val.json'
    
    # Get normalization parameters
    mean = data_config['normalization']['mean']
    std = data_config['normalization']['std']
    image_size = 96
    
    # Base transforms (resize + normalize)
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


def run_rl_search_quick():
    """Run quick RL search with 20 iterations."""
    
    print("\n" + "="*70)
    print("QUICK RL SEARCH - 20 Iterations")
    print("="*70)
    print("\nThis will run 20 iterations with 10 policies per iteration")
    print("Expected time: 2-3 hours (GPU) or 10-15 hours (CPU)")
    print("="*70 + "\n")
    
    # Configuration
    set_seeds(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    num_iterations = 20
    policies_per_iteration = 10
    num_epochs = 15
    subset_size = '10pc'  # Use 10% for speed
    
    print(f"Configuration:")
    print(f"  Device: {device}")
    print(f"  Iterations: {num_iterations}")
    print(f"  Policies/iteration: {policies_per_iteration}")
    print(f"  Total evaluations: {num_iterations * policies_per_iteration}")
    print(f"  Training subset: {subset_size} (140 images)")
    print(f"  Epochs per policy: {num_epochs}")
    print(f"  Random seed: 42\n")
    
    # Load data
    print("Loading datasets...")
    data_config = load_config()
    train_dataset, val_dataset = create_datasets(data_config, subset_size)
    print(f"  Training: {len(train_dataset)} images")
    print(f"  Validation: {len(val_dataset)} images\n")
    
    # Get search space
    op_names = get_search_space('full')
    num_operations = len(op_names)
    print(f"Search space: {num_operations} operations")
    print(f"Operations: {', '.join(op_names[:5])}...\n")
    
    # Create controller
    print("Creating LSTM Controller...")
    controller = LSTMController(
        num_operations=num_operations,
        num_sub_policies=5,
        ops_per_sub_policy=2,
        hidden_size=100,
        num_layers=1,
        temperature=1.0
    ).to(device)
    
    num_params = sum(p.numel() for p in controller.parameters())
    print(f"  Controller parameters: {num_params:,}")
    print(f"  Hidden size: 100")
    print(f"  LSTM layers: 1\n")
    
    # Create trainer
    print("Creating REINFORCE Trainer...")
    trainer = REINFORCETrainer(
        controller=controller,
        lr=0.00035,
        entropy_weight=0.0001
    )
    print(f"  Learning rate: 0.00035")
    print(f"  Entropy weight: 0.0001\n")
    
    # Create evaluator
    print("Creating Policy Evaluator...")
    evaluator = PolicyEvaluator(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        num_classes=14,
        device=device,
        num_epochs=num_epochs,
        batch_size=64,
        lr=0.01,
        use_amp=False
    )
    print(f"  Batch size: 64")
    print(f"  Learning rate: 0.01\n")
    
    # Tracking
    best_policy = None
    best_reward = 0.0
    history = []
    
    baseline_f1 = 0.5756  # From baselines
    print(f"Target to beat: {baseline_f1:.4f} (baseline F1)\n")
    
    # Results directory
    results_dir = Path(__file__).parent / 'results' / 'rl_search'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("STARTING RL SEARCH")
    print("="*70 + "\n")
    
    total_start = time.time()
    
    # Main RL loop
    for iteration in range(1, num_iterations + 1):
        iter_start = time.time()
        
        print(f"\n{'='*70}")
        print(f"ITERATION {iteration}/{num_iterations}")
        print(f"{'='*70}")
        
        # Step 1: Generate policies
        print(f"\nStep 1: Generating {policies_per_iteration} policies...")
        
        # Generate policies using controller
        with torch.no_grad():
            operations, probabilities, magnitudes, log_probs_dict = controller.forward(
                batch_size=policies_per_iteration
            )
        
        # Convert to Policy objects
        policies = []
        for b in range(policies_per_iteration):
            sub_policies = []
            for s in range(5):  # 5 sub-policies
                sub_policy = []
                for o in range(2):  # 2 operations per sub-policy
                    op_idx = operations[b, s, o].item()
                    prob_idx = probabilities[b, s, o].item()
                    mag_idx = magnitudes[b, s, o].item()
                    
                    op_name = op_names[op_idx]
                    prob = prob_idx / 10.0  # Convert index to 0.0-1.0
                    mag = mag_idx
                    
                    sub_policy.append((op_name, prob, mag))
                sub_policies.append(sub_policy)
            
            policies.append(Policy(sub_policies=sub_policies))
        
        print(f"  Generated {len(policies)} policies")
        
        # Step 2: Evaluate policies
        print(f"\nStep 2: Evaluating policies...")
        rewards = []
        
        for p_idx, policy in enumerate(policies):
            eval_start = time.time()
            print(f"  Policy {p_idx + 1}/{policies_per_iteration}...", end=' ')
            
            try:
                results = evaluator.evaluate_policy(policy, verbose=False)
                reward = results['val_f1']
                rewards.append(reward)
                
                eval_time = time.time() - eval_start
                print(f"F1 = {reward:.4f} ({eval_time:.1f}s)")
                
            except Exception as e:
                print(f"ERROR: {e}")
                rewards.append(0.0)
        
        # Step 3: Update controller
        print(f"\nStep 3: Updating controller with REINFORCE...")
        
        # Convert rewards to tensor
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        
        # Update with REINFORCE
        update_info = trainer.update(log_probs_dict, rewards_tensor)
        
        print(f"  Policy loss: {update_info['policy_loss']:.4f}")
        print(f"  Total loss: {update_info['total_loss']:.4f}")
        print(f"  Baseline: {update_info['baseline']:.4f}")
        
        # Step 4: Track progress
        best_this_iter = max(rewards)
        avg_this_iter = np.mean(rewards)
        best_idx = rewards.index(best_this_iter)
        
        if best_this_iter > best_reward:
            best_reward = best_this_iter
            best_policy = policies[best_idx]
            print(f"\n  🎉 NEW BEST! F1 = {best_reward:.4f}")
            
            if best_reward > baseline_f1:
                improvement = ((best_reward - baseline_f1) / baseline_f1) * 100
                print(f"  🚀 BEATS BASELINE by {improvement:.2f}%!")
        
        # Record history
        history.append({
            'iteration': iteration,
            'best_reward': best_this_iter,
            'avg_reward': avg_this_iter,
            'rewards': rewards,
            'update_info': {k: float(v) if torch.is_tensor(v) else v 
                           for k, v in update_info.items()}
        })
        
        # Summary
        iter_time = time.time() - iter_start
        elapsed = time.time() - total_start
        remaining = (iter_time * (num_iterations - iteration))
        
        print(f"\nIteration Summary:")
        print(f"  Best F1: {best_this_iter:.4f}")
        print(f"  Average F1: {avg_this_iter:.4f}")
        print(f"  Global best: {best_reward:.4f}")
        print(f"  Time: {iter_time/60:.1f} minutes")
        print(f"  Elapsed: {elapsed/60:.1f} minutes")
        print(f"  Estimated remaining: {remaining/60:.1f} minutes")
        
        # Save checkpoint every 5 iterations
        if iteration % 5 == 0:
            checkpoint = {
                'iteration': iteration,
                'controller_state': controller.state_dict(),
                'optimizer_state': trainer.optimizer.state_dict(),
                'best_policy': best_policy.to_dict() if best_policy else None,
                'best_reward': best_reward,
                'history': history
            }
            checkpoint_file = results_dir / f'checkpoint_iter{iteration}.pt'
            torch.save(checkpoint, checkpoint_file)
            print(f"\n  Checkpoint saved: {checkpoint_file.name}")
    
    # Final results
    total_time = time.time() - total_start
    
    print(f"\n\n{'='*70}")
    print("RL SEARCH COMPLETE!")
    print(f"{'='*70}")
    print(f"\nTotal time: {total_time/3600:.2f} hours")
    print(f"Best F1: {best_reward:.4f}")
    print(f"Baseline F1: {baseline_f1:.4f}")
    
    if best_reward > baseline_f1:
        improvement = ((best_reward - baseline_f1) / baseline_f1) * 100
        print(f"Improvement: +{improvement:.2f}% ✅")
    else:
        print(f"Did not beat baseline")
    
    # Save best policy
    if best_policy:
        policy_dict = best_policy.to_dict()
        policy_file = results_dir / 'best_policy.json'
        
        with open(policy_file, 'w') as f:
            json.dump({
                'policy': policy_dict,
                'f1_score': best_reward,
                'baseline_f1': baseline_f1,
                'iterations': num_iterations,
                'total_evaluations': num_iterations * policies_per_iteration
            }, f, indent=2)
        
        print(f"\nBest policy saved: {policy_file}")
        
        # Print policy
        print(f"\nBest Policy Structure:")
        for i, sub in enumerate(best_policy.sub_policies, 1):
            print(f"  Sub-policy {i}:")
            for op_name, prob, mag in sub:
                print(f"    {op_name:20s} prob={prob:.2f}  mag={mag}")
    
    # Save history
    history_file = results_dir / 'search_history.json'
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nSearch history saved: {history_file}")
    print(f"\nAll results in: {results_dir}")
    print(f"\n{'='*70}\n")


if __name__ == '__main__':
    run_rl_search_quick()
