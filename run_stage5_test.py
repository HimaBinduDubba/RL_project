"""
Stage 5 TEST: Quick test of RL controller setup.

Tests the LSTM controller and REINFORCE trainer with dummy evaluations
to verify the implementation works before running the full search.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import yaml
from rl_controller import LSTMController, REINFORCETrainer
from search_space import get_search_space


def test_controller():
    """Test the LSTM controller."""
    print("\n" + "="*70)
    print("TESTING LSTM CONTROLLER")
    print("="*70 + "\n")
    
    # Get operations
    op_names = get_search_space('full')
    num_operations = len(op_names)
    
    print(f"Number of operations: {num_operations}")
    print(f"Operations: {op_names}\n")
    
    # Create controller
    controller = LSTMController(
        num_operations=num_operations,
        num_sub_policies=5,
        ops_per_sub_policy=2,
        hidden_size=128,
        num_layers=2,
        temperature=1.0
    )
    
    print(f"Controller parameters: {sum(p.numel() for p in controller.parameters()):,}")
    print(f"Controller steps: {controller.num_steps}\n")
    
    # Generate policies
    print("Generating 4 policies...")
    batch_size = 4
    operations, probabilities, magnitudes, log_probs = controller(batch_size=batch_size)
    
    print(f"Operations shape: {operations.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Magnitudes shape: {magnitudes.shape}\n")
    
    # Decode policies
    print("Decoded policies:\n")
    policies = controller.decode_policy(operations, probabilities, magnitudes, op_names)
    
    for i, policy in enumerate(policies):
        print(f"Policy {i+1}:")
        for j, sub_policy in enumerate(policy):
            print(f"  Sub-policy {j+1}: {sub_policy}")
        print()
    
    # Check log probs
    print(f"Log prob shapes:")
    for key, value in log_probs.items():
        print(f"  {key}: {value.shape}, sum: {value.sum(dim=1).mean():.4f}")
    
    print("\n[CONTROLLER TEST PASSED]\n")
    
    return controller, op_names


def test_trainer(controller):
    """Test the REINFORCE trainer."""
    print("\n" + "="*70)
    print("TESTING REINFORCE TRAINER")
    print("="*70 + "\n")
    
    # Create trainer
    trainer = REINFORCETrainer(
        controller=controller,
        baseline_decay=0.95,
        entropy_weight=0.0001,
        lr=0.00035,
        clip_grad_norm=5.0
    )
    
    print(f"Trainer initialized")
    print(f"Optimizer: {type(trainer.optimizer).__name__}")
    print(f"Baseline: {trainer.baseline}\n")
    
    # Simulate training for a few steps
    print("Simulating 3 training steps...\n")
    
    for step in range(1, 4):
        # Generate policies
        operations, probabilities, magnitudes, log_probs = controller(batch_size=8)
        
        # Simulate rewards (random F1 scores)
        rewards = torch.rand(8) * 0.3 + 0.1  # Random between 0.1 and 0.4
        
        # Update
        metrics = trainer.update(log_probs, rewards)
        
        print(f"Step {step}:")
        print(f"  Reward: {metrics['reward_mean']:.4f} +/- {metrics['reward_std']:.4f}")
        print(f"  Baseline: {metrics['baseline']:.4f}")
        print(f"  Advantage: {metrics['advantage_mean']:.4f}")
        print(f"  Policy loss: {metrics['policy_loss']:.4f}")
        print(f"  Total loss: {metrics['total_loss']:.4f}\n")
    
    print("[TRAINER TEST PASSED]\n")
    
    return trainer


def test_policy_creation(op_names):
    """Test creating Policy objects from controller output."""
    print("\n" + "="*70)
    print("TESTING POLICY CREATION")
    print("="*70 + "\n")
    
    from augmentations import Policy
    
    # Create a sample decoded policy (must have 5 sub-policies)
    decoded_policy = [
        [('Rotate', 0.8, 5), ('Brightness', 0.6, 3)],
        [('TranslateX', 0.7, 4), ('Contrast', 0.5, 2)],
        [('ShearY', 0.9, 7), ('Color', 0.4, 1)],
        [('Cutout', 0.6, 3), ('Sharpness', 0.7, 4)],
        [('AutoContrast', 0.5, 2), ('Equalize', 0.8, 6)],
    ]
    
    print("Sample decoded policy:")
    for i, sub_policy in enumerate(decoded_policy):
        print(f"  Sub-policy {i+1}: {sub_policy}")
    print()
    
    # Convert to Policy object
    policy = Policy(sub_policies=decoded_policy)
    
    print("Policy object created:")
    print(policy)
    print()
    
    print("[POLICY CREATION TEST PASSED]\n")


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("STAGE 5: RL CONTROLLER TESTS")
    print("="*70)
    
    # Test controller
    controller, op_names = test_controller()
    
    # Test trainer
    trainer = test_trainer(controller)
    
    # Test policy creation
    test_policy_creation(op_names)
    
    print("\n" + "="*70)
    print("ALL TESTS PASSED!")
    print("="*70)
    print("\nStage 5 components are ready for full RL search.")
    print("\nNext steps:")
    print("  1. Wait for baseline experiments to complete (Stage 4)")
    print("  2. Run full RL search with run_stage6.py")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
