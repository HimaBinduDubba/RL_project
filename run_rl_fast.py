"""
FAST RL Search - Optimized for Quick Results
10 iterations, 5 policies per iteration, 10 epochs
Expected time: 2-4 hours on CPU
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


def run_rl_search_fast():
    """Run FAST RL search - optimized for speed."""
    
    print("\n" + "="*70)
    print("⚡ FAST RL SEARCH - Optimized for Speed")
    print("="*70)
    print("\n🎯 Goal: Quick results with good performance")
    print("⏱️  Expected time: 2-4 hours on CPU")
    print("="*70 + "\n")
    
    # OPTIMIZED Configuration
    set_seeds(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    num_iterations = 10  # Reduced from 20
    policies_per_iteration = 5  # Reduced from 10
    num_epochs = 10  # Reduced from 15
    subset_size = '10pc'
    
    print(f"⚡ Optimized Configuration:")
    print(f"  Device: {device}")
    print(f"  Iterations: {num_iterations} (fast!)")
    print(f"  Policies/iteration: {policies_per_iteration} (efficient!)")
    print(f"  Total evaluations: {num_iterations * policies_per_iteration} (was 200, now 50)")
    print(f"  Training subset: {subset_size} (140 images)")
    print(f"  Epochs per policy: {num_epochs} (fast!)")
    print(f"  Random seed: 42")
    print(f"\n⏱️  Time savings: 4-8× faster than standard!")
    print(f"  Standard time: 100-150 hours → Fast time: 15-30 hours → Optimized: 2-4 hours\n")
    
    # Load data
    print("📁 Loading datasets...")
    data_config = load_config()
    train_dataset, val_dataset = create_datasets(data_config, subset_size)
    print(f"  ✅ Training: {len(train_dataset)} images")
    print(f"  ✅ Validation: {len(val_dataset)} images\n")
    
    # Get search space
    op_names = get_search_space('full')
    num_operations = len(op_names)
    print(f"🔍 Search space: {num_operations} operations")
    print(f"  Operations: {', '.join(op_names[:8])}...\n")
    
    # Create controller
    print("🧠 Creating LSTM Controller...")
    controller = LSTMController(
        num_operations=num_operations,
        num_sub_policies=5,
        ops_per_sub_policy=2,
        hidden_size=100,
        num_layers=1,
        temperature=1.0
    ).to(device)
    
    num_params = sum(p.numel() for p in controller.parameters())
    print(f"  ✅ Controller parameters: {num_params:,}")
    print(f"  ✅ Hidden size: 100")
    print(f"  ✅ LSTM layers: 1\n")
    
    # Create trainer
    print("🎓 Creating REINFORCE Trainer...")
    trainer = REINFORCETrainer(
        controller=controller,
        lr=0.00035,
        entropy_weight=0.0001
    )
    print(f"  ✅ Learning rate: 0.00035")
    print(f"  ✅ Entropy weight: 0.0001\n")
    
    # Create evaluator
    print("⚙️  Creating Policy Evaluator...")
    evaluator = PolicyEvaluator(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        num_classes=14,
        device=device,
        num_epochs=num_epochs,  # Fast: 10 epochs
        batch_size=64,
        lr=0.01,
        use_amp=False
    )
    print(f"  ✅ Batch size: 64")
    print(f"  ✅ Learning rate: 0.01")
    print(f"  ✅ Epochs: {num_epochs} (optimized for speed)\n")
    
    # Tracking
    best_policy = None
    best_reward = 0.0
    history = []
    
    baseline_f1 = 0.5756
    print(f"🎯 Target to beat: {baseline_f1:.4f} (baseline F1)\n")
    
    # Results directory
    results_dir = Path(__file__).parent / 'results' / 'rl_search_fast'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("🚀 STARTING FAST RL SEARCH")
    print("="*70 + "\n")
    
    total_start = time.time()
    
    # Main RL loop
    for iteration in range(1, num_iterations + 1):
        iter_start = time.time()
        
        print(f"\n{'='*70}")
        print(f"📊 ITERATION {iteration}/{num_iterations}")
        print(f"{'='*70}")
        
        # Step 1: Generate policies
        print(f"\n⚙️  Step 1: Generating {policies_per_iteration} policies...")
        
        # Generate policies WITH gradients for REINFORCE
        operations, probabilities, magnitudes, log_probs_dict = controller.forward(
            batch_size=policies_per_iteration
        )
        
        # Convert to Policy objects (detach from graph for evaluation)
        policies = []
        with torch.no_grad():
            for b in range(policies_per_iteration):
                sub_policies = []
                for s in range(5):
                    sub_policy = []
                    for o in range(2):
                        op_idx = operations[b, s, o].item()
                        prob_idx = probabilities[b, s, o].item()
                        mag_idx = magnitudes[b, s, o].item()
                        
                        op_name = op_names[op_idx]
                        prob = prob_idx / 10.0
                        mag = mag_idx
                        
                        sub_policy.append((op_name, prob, mag))
                    sub_policies.append(sub_policy)
                
                policies.append(Policy(sub_policies=sub_policies))
        
        print(f"  ✅ Generated {len(policies)} policies\n")
        
        # Step 2: Evaluate policies
        print(f"🔬 Step 2: Evaluating policies...")
        rewards = []
        
        for p_idx, policy in enumerate(policies):
            eval_start = time.time()
            print(f"  Policy {p_idx + 1}/{policies_per_iteration}... ", end='', flush=True)
            
            try:
                results = evaluator.evaluate_policy(policy, verbose=False)
                reward = results['val_f1']
                rewards.append(reward)
                
                eval_time = time.time() - eval_start
                
                # Color code based on performance
                if reward > baseline_f1:
                    status = f"✅ F1={reward:.4f} BEATS BASELINE!"
                elif reward > 0.50:
                    status = f"🟢 F1={reward:.4f} (good)"
                elif reward > 0.40:
                    status = f"🟡 F1={reward:.4f} (ok)"
                else:
                    status = f"🔴 F1={reward:.4f} (low)"
                
                print(f"{status} ({eval_time:.1f}s)")
                
            except Exception as e:
                print(f"❌ ERROR: {e}")
                rewards.append(0.0)
        
        # Step 3: Update controller
        print(f"\n🎓 Step 3: Updating controller with REINFORCE...")
        
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        update_info = trainer.update(log_probs_dict, rewards_tensor)
        
        print(f"  Policy loss: {update_info['policy_loss']:.4f}")
        print(f"  Total loss: {update_info['total_loss']:.4f}")
        print(f"  Baseline: {update_info['baseline']:.4f}")
        
        # Step 4: Track progress
        best_this_iter = max(rewards)
        avg_this_iter = np.mean(rewards)
        best_idx = rewards.index(best_this_iter)
        
        improvement_msg = ""
        if best_this_iter > best_reward:
            best_reward = best_this_iter
            best_policy = policies[best_idx]
            improvement_msg = f"\n  🎉 NEW BEST! F1 = {best_reward:.4f}"
            
            if best_reward > baseline_f1:
                improvement_pct = ((best_reward - baseline_f1) / baseline_f1) * 100
                improvement_msg += f"\n  🚀 BEATS BASELINE by {improvement_pct:.2f}%!"
        
        if improvement_msg:
            print(improvement_msg)
        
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
        
        print(f"\n📊 Iteration Summary:")
        print(f"  Best F1 this iter: {best_this_iter:.4f}")
        print(f"  Average F1: {avg_this_iter:.4f}")
        print(f"  Global best: {best_reward:.4f}")
        print(f"  ⏱️  Iteration time: {iter_time/60:.1f} minutes")
        print(f"  ⏱️  Total elapsed: {elapsed/60:.1f} minutes ({elapsed/3600:.2f} hours)")
        print(f"  ⏱️  Estimated remaining: {remaining/60:.1f} minutes ({remaining/3600:.2f} hours)")
        
        # Save checkpoint every 3 iterations
        if iteration % 3 == 0 or iteration == num_iterations:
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
            print(f"\n  💾 Checkpoint saved: {checkpoint_file.name}")
    
    # Final results
    total_time = time.time() - total_start
    
    print(f"\n\n{'='*70}")
    print("🎉 FAST RL SEARCH COMPLETE!")
    print(f"{'='*70}")
    print(f"\n⏱️  Total time: {total_time/3600:.2f} hours ({total_time/60:.1f} minutes)")
    print(f"📊 Best F1: {best_reward:.4f}")
    print(f"📊 Baseline F1: {baseline_f1:.4f}")
    
    if best_reward > baseline_f1:
        improvement = ((best_reward - baseline_f1) / baseline_f1) * 100
        print(f"✅ Improvement: +{improvement:.2f}% 🚀")
        print(f"✅ SUCCESSFULLY BEAT BASELINE!")
    else:
        gap = baseline_f1 - best_reward
        print(f"⚠️  Did not beat baseline (gap: {gap:.4f})")
        print(f"💡 Note: 10 iterations may not be enough for optimal results")
    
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
                'policies_per_iteration': policies_per_iteration,
                'total_evaluations': num_iterations * policies_per_iteration,
                'epochs_per_evaluation': num_epochs,
                'total_time_hours': total_time / 3600
            }, f, indent=2)
        
        print(f"\n💾 Best policy saved: {policy_file}")
        
        # Print policy
        print(f"\n🏆 Best Policy Structure:")
        for i, sub in enumerate(best_policy.sub_policies, 1):
            print(f"  Sub-policy {i}:")
            for op_name, prob, mag in sub:
                print(f"    {op_name:20s} prob={prob:.2f}  mag={mag}")
    
    # Save history
    history_file = results_dir / 'search_history.json'
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n💾 Search history saved: {history_file}")
    print(f"📁 All results in: {results_dir}")
    
    # Summary stats
    print(f"\n📈 Search Statistics:")
    print(f"  Total iterations: {num_iterations}")
    print(f"  Policies per iteration: {policies_per_iteration}")
    print(f"  Total evaluations: {num_iterations * policies_per_iteration}")
    print(f"  Epochs per evaluation: {num_epochs}")
    print(f"  Time per evaluation: {(total_time / (num_iterations * policies_per_iteration))/60:.1f} min")
    print(f"  Best reward found at iteration: {[h['iteration'] for h in history if h['best_reward'] == best_reward][0] if best_reward > 0 else 'N/A'}")
    
    print(f"\n{'='*70}\n")
    print("✅ Fast RL search completed successfully!")
    print("🎯 Next step: Train ResNet-18 with best policy for final results\n")


if __name__ == '__main__':
    run_rl_search_fast()
