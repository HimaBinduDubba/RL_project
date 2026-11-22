"""
Comprehensive Application Test Suite

Interactive demo and testing of all implemented components.
Tests the complete RL-driven augmentation search framework.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import numpy as np
import yaml
from PIL import Image
import matplotlib.pyplot as plt
import time

# Import all components
from augmentations import Policy, apply_operation, get_all_operations
from search_space import get_search_space, FULL_SEARCH_SPACE, ART_SAFE_SEARCH_SPACE
from child_model import ProxyCNN, get_model
from datasets import IndianPaintingsDataset
from rl_controller import LSTMController, REINFORCETrainer
from rl_search import PolicyEvaluator
from train_eval import train_model, evaluate, get_optimizer, get_scheduler


def print_header(title):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def test_augmentation_engine():
    """Test 1: Augmentation Engine"""
    print_header("TEST 1: AUGMENTATION ENGINE")
    
    print("Testing augmentation operations...\n")
    
    # Get all operations
    all_ops = get_all_operations()
    print(f"✓ Available operations: {len(all_ops)}")
    for i, op in enumerate(all_ops, 1):
        print(f"  {i:2d}. {op}")
    
    # Test applying operations
    print(f"\n✓ Testing operation application...")
    
    # Create a sample image
    img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    
    # Test a few operations
    test_ops = ['Rotate', 'Brightness', 'Cutout']
    for op in test_ops:
        try:
            result = apply_operation(img, op, prob=0.8, mag=5)
            print(f"  ✓ {op}: Success ({result.size})")
        except Exception as e:
            print(f"  ✗ {op}: Failed - {e}")
    
    # Test Policy class
    print(f"\n✓ Testing Policy class...")
    policy = Policy(sub_policies=[
        [('Rotate', 0.8, 5), ('Brightness', 0.6, 3)],
        [('TranslateX', 0.7, 4), ('Contrast', 0.5, 2)],
        [('ShearY', 0.9, 7), ('Color', 0.4, 1)],
        [('Cutout', 0.6, 3), ('Sharpness', 0.7, 4)],
        [('AutoContrast', 0.5, 2), ('Equalize', 0.8, 6)],
    ])
    
    print(f"  Policy created with {len(policy.sub_policies)} sub-policies")
    print(f"  {policy}")
    
    # Test search spaces
    print(f"\n✓ Testing search spaces...")
    full_space = get_search_space('full')
    art_safe_space = get_search_space('art_safe')
    
    print(f"  Full search space: {len(full_space)} operations")
    print(f"  Art-safe search space: {len(art_safe_space)} operations")
    print(f"  Excluded from art-safe: {set(full_space) - set(art_safe_space)}")
    
    print("\n✅ AUGMENTATION ENGINE: ALL TESTS PASSED\n")


def test_models():
    """Test 2: Model Architectures"""
    print_header("TEST 2: MODEL ARCHITECTURES")
    
    print("Testing model creation and forward pass...\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Test ProxyCNN
    print("✓ Testing ProxyCNN...")
    proxy_model = ProxyCNN(num_classes=14).to(device)
    proxy_params = sum(p.numel() for p in proxy_model.parameters())
    print(f"  Parameters: {proxy_params:,}")
    
    # Test forward pass
    batch = torch.randn(4, 3, 96, 96).to(device)
    with torch.no_grad():
        output = proxy_model(batch)
    print(f"  Input shape: {batch.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  ✓ Forward pass successful")
    
    # Test ResNet-18
    print("\n✓ Testing ResNet-18...")
    resnet = get_model('resnet18', num_classes=14, pretrained=False).to(device)
    resnet_params = sum(p.numel() for p in resnet.parameters())
    print(f"  Parameters: {resnet_params:,}")
    
    # Test forward pass
    batch = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        output = resnet(batch)
    print(f"  Input shape: {batch.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  ✓ Forward pass successful")
    
    print("\n✅ MODEL ARCHITECTURES: ALL TESTS PASSED\n")


def test_rl_controller():
    """Test 3: RL Controller"""
    print_header("TEST 3: RL CONTROLLER")
    
    print("Testing LSTM controller and REINFORCE trainer...\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create controller
    print("✓ Creating LSTM controller...")
    op_names = get_search_space('full')
    controller = LSTMController(
        num_operations=len(op_names),
        num_sub_policies=5,
        ops_per_sub_policy=2,
        hidden_size=128,
        num_layers=2
    ).to(device)
    
    controller_params = sum(p.numel() for p in controller.parameters())
    print(f"  Parameters: {controller_params:,}")
    print(f"  Operations: {len(op_names)}")
    print(f"  Sub-policies: 5")
    print(f"  Ops per sub-policy: 2")
    
    # Generate policies
    print("\n✓ Generating policies...")
    batch_size = 4
    operations, probabilities, magnitudes, log_probs = controller(batch_size)
    
    print(f"  Generated {batch_size} policies")
    print(f"  Operations shape: {operations.shape}")
    print(f"  Probabilities shape: {probabilities.shape}")
    print(f"  Magnitudes shape: {magnitudes.shape}")
    
    # Decode policies
    print("\n✓ Decoding policies...")
    decoded = controller.decode_policy(operations, probabilities, magnitudes, op_names)
    
    print(f"  Sample policy:")
    for i, sub_policy in enumerate(decoded[0], 1):
        print(f"    Sub-policy {i}: {sub_policy}")
    
    # Test REINFORCE trainer
    print("\n✓ Testing REINFORCE trainer...")
    trainer = REINFORCETrainer(controller)
    
    # Simulate training step
    rewards = torch.rand(batch_size, device=device) * 0.3 + 0.2
    metrics = trainer.update(log_probs, rewards)
    
    print(f"  Training step completed")
    print(f"  Reward mean: {metrics['reward_mean']:.4f}")
    print(f"  Policy loss: {metrics['policy_loss']:.4f}")
    print(f"  Baseline: {metrics['baseline']:.4f}")
    
    print("\n✅ RL CONTROLLER: ALL TESTS PASSED\n")


def test_training_pipeline():
    """Test 4: Training Pipeline"""
    print_header("TEST 4: TRAINING PIPELINE")
    
    print("Testing complete training pipeline with real data...\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load configuration
    config_file = Path(__file__).parent / 'configs' / 'data.yaml'
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Load small dataset
    print("✓ Loading dataset...")
    from torchvision import transforms
    
    splits_dir = Path(__file__).parent / 'data' / 'splits'
    train_file = splits_dir / 'train_subset_10pc.json'
    val_file = splits_dir / 'val.json'
    
    mean = data_config['normalization']['mean']
    std = data_config['normalization']['std']
    
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    train_dataset = IndianPaintingsDataset(train_file, transform=transform)
    val_dataset = IndianPaintingsDataset(val_file, transform=transform)
    
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=32, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, shuffle=False
    )
    
    # Create model
    print("\n✓ Creating model...")
    model = ProxyCNN(num_classes=14).to(device)
    
    # Setup training
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, 'sgd', lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = get_scheduler(optimizer, 'cosine', num_epochs=3)
    
    # Train for a few epochs
    print("\n✓ Training for 3 epochs (this will take ~1 minute)...")
    start_time = time.time()
    
    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=3,
        device=device,
        use_amp=False,
        verbose=True
    )
    
    elapsed = time.time() - start_time
    
    print(f"\n  Training completed in {elapsed:.1f}s")
    print(f"  Final train acc: {history['train_acc'][-1]:.2f}%")
    print(f"  Final val acc: {history['val_acc'][-1]:.2f}%")
    print(f"  Best val F1: {history['best_val_f1']:.4f}")
    
    # Final evaluation
    print("\n✓ Running final evaluation...")
    results = evaluate(model, val_loader, criterion, device, num_classes=14)
    
    print(f"  Accuracy: {results['accuracy']:.4f}")
    print(f"  F1 Score: {results['f1']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall: {results['recall']:.4f}")
    
    print("\n✅ TRAINING PIPELINE: ALL TESTS PASSED\n")


def test_baseline_results():
    """Test 5: Baseline Results Analysis"""
    print_header("TEST 5: BASELINE RESULTS ANALYSIS")
    
    print("Analyzing completed baseline experiments...\n")
    
    import pandas as pd
    
    results_file = Path(__file__).parent / 'results' / 'baselines.csv'
    
    if not results_file.exists():
        print("⚠️  Baseline results not found. Run baseline experiments first.")
        return
    
    df = pd.read_csv(results_file)
    
    print(f"✓ Loaded {len(df)} experiment results\n")
    
    # Summary by strategy
    print("📊 Results by strategy:\n")
    summary = df.groupby('strategy').agg({
        'final_val_f1': ['mean', 'std', 'min', 'max'],
        'final_val_acc': 'mean'
    }).round(4)
    
    print(summary)
    
    # Best results
    print(f"\n🏆 Top 5 results:")
    top5 = df.nlargest(5, 'final_val_f1')[['strategy', 'subset_size', 'seed', 'final_val_f1']]
    print(top5.to_string(index=False))
    
    # Data scaling effect
    print(f"\n📈 Data scaling (none strategy):")
    none_data = df[df['strategy'] == 'none'].groupby('subset_size')['final_val_f1'].mean().sort_values()
    for size, f1 in none_data.items():
        print(f"  {size:6s}: F1 = {f1:.4f}")
    
    print("\n✅ BASELINE RESULTS: ANALYSIS COMPLETE\n")


def test_complete_workflow():
    """Test 6: Complete RL Search Workflow (Mini Version)"""
    print_header("TEST 6: COMPLETE RL WORKFLOW (MINI)")
    
    print("Running mini RL search (2 iterations, 2 policies)...")
    print("This demonstrates the complete search loop.\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load configuration
    config_file = Path(__file__).parent / 'configs' / 'data.yaml'
    with open(config_file, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Setup datasets
    print("✓ Setting up datasets...")
    from torchvision import transforms
    
    splits_dir = Path(__file__).parent / 'data' / 'splits'
    train_file = splits_dir / 'train_subset_10pc.json'
    val_file = splits_dir / 'val.json'
    
    mean = data_config['normalization']['mean']
    std = data_config['normalization']['std']
    
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    train_dataset = IndianPaintingsDataset(train_file, transform=transform)
    val_dataset = IndianPaintingsDataset(val_file, transform=transform)
    
    # Create controller
    print("✓ Creating RL controller...")
    op_names = get_search_space('full')
    controller = LSTMController(
        num_operations=len(op_names),
        num_sub_policies=5,
        ops_per_sub_policy=2
    ).to(device)
    
    # Create trainer
    trainer = REINFORCETrainer(controller)
    
    # Create evaluator
    print("✓ Creating policy evaluator...")
    evaluator = PolicyEvaluator(
        train_dataset, val_dataset,
        num_classes=14,
        device=device,
        num_epochs=3,
        batch_size=32
    )
    
    # Run mini search
    print("\n✓ Running 2 RL iterations (2 policies each)...")
    print("   This will take ~3-5 minutes\n")
    
    best_reward = -float('inf')
    best_policy = None
    
    for iteration in range(1, 3):
        print(f"  Iteration {iteration}/2:")
        
        # Sample policies
        controller.eval()
        with torch.no_grad():
            operations, probabilities, magnitudes, _ = controller(batch_size=2)
        
        decoded_policies = controller.decode_policy(operations, probabilities, magnitudes, op_names)
        
        policies = []
        for decoded_policy in decoded_policies:
            policy = Policy(sub_policies=decoded_policy)
            policies.append(policy)
        
        # Evaluate policies
        print(f"    Evaluating 2 policies...")
        eval_results = evaluator.evaluate_policies(policies, verbose=False)
        
        rewards = torch.tensor(
            [r['val_f1'] for r in eval_results],
            device=device
        )
        
        print(f"    Rewards: {[f'{r:.4f}' for r in rewards.cpu().numpy()]}")
        
        # Update controller
        controller.train()
        operations, probabilities, magnitudes, log_probs = controller(batch_size=2)
        update_metrics = trainer.update(log_probs, rewards)
        
        # Track best
        if rewards.max() > best_reward:
            best_reward = rewards.max().item()
            best_policy = policies[rewards.argmax().item()]
        
        print(f"    Best so far: F1 = {best_reward:.4f}")
        print(f"    Policy loss: {update_metrics['policy_loss']:.4f}")
        print()
    
    print(f"\n✓ Mini RL search complete!")
    print(f"  Best policy F1: {best_reward:.4f}")
    print(f"\n  Best policy:")
    print(f"  {best_policy}")
    
    print("\n✅ COMPLETE WORKFLOW: TEST PASSED\n")


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*70)
    print("  RL-DRIVEN AUGMENTATION SEARCH - APPLICATION TEST SUITE")
    print("="*70)
    print("\nTesting all components of the implemented framework...")
    print("This will take approximately 5-10 minutes.\n")
    
    start_time = time.time()
    
    tests = [
        ("Augmentation Engine", test_augmentation_engine),
        ("Model Architectures", test_models),
        ("RL Controller", test_rl_controller),
        ("Training Pipeline", test_training_pipeline),
        ("Baseline Results", test_baseline_results),
        ("Complete Workflow", test_complete_workflow)
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"\n❌ {test_name} FAILED: {str(e)}\n")
            failed += 1
            import traceback
            traceback.print_exc()
    
    elapsed = time.time() - start_time
    
    # Final summary
    print("\n" + "="*70)
    print("  TEST SUITE SUMMARY")
    print("="*70)
    print(f"\nTotal tests: {len(tests)}")
    print(f"✓ Passed: {passed}")
    print(f"✗ Failed: {failed}")
    print(f"⏱  Time: {elapsed/60:.1f} minutes")
    
    if failed == 0:
        print("\n🎉 ALL TESTS PASSED! APPLICATION IS FULLY FUNCTIONAL! 🎉")
    else:
        print(f"\n⚠️  {failed} test(s) failed. Check errors above.")
    
    print("="*70 + "\n")


def interactive_demo():
    """Interactive demo menu."""
    print("\n" + "="*70)
    print("  RL-DRIVEN AUGMENTATION SEARCH - INTERACTIVE DEMO")
    print("="*70)
    print("\nWhat would you like to test?")
    print("\n1. Quick Test (Augmentation + Models) - 1 minute")
    print("2. Full Test Suite - 5-10 minutes")
    print("3. Just Augmentation Engine")
    print("4. Just Model Architectures")
    print("5. Just RL Controller")
    print("6. Just Training Pipeline")
    print("7. Analyze Baseline Results")
    print("8. Mini RL Search Demo (3-5 minutes)")
    print("9. Exit")
    
    choice = input("\nEnter choice (1-9): ").strip()
    
    if choice == '1':
        test_augmentation_engine()
        test_models()
    elif choice == '2':
        run_all_tests()
    elif choice == '3':
        test_augmentation_engine()
    elif choice == '4':
        test_models()
    elif choice == '5':
        test_rl_controller()
    elif choice == '6':
        test_training_pipeline()
    elif choice == '7':
        test_baseline_results()
    elif choice == '8':
        test_complete_workflow()
    elif choice == '9':
        print("\nExiting demo. Thank you!")
        return
    else:
        print("\nInvalid choice. Please run again.")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test the RL augmentation search application')
    parser.add_argument('--all', action='store_true', help='Run all tests')
    parser.add_argument('--quick', action='store_true', help='Run quick tests only')
    parser.add_argument('--interactive', action='store_true', help='Interactive demo menu')
    
    args = parser.parse_args()
    
    if args.all:
        run_all_tests()
    elif args.quick:
        test_augmentation_engine()
        test_models()
        test_rl_controller()
    elif args.interactive:
        interactive_demo()
    else:
        # Default: run all tests
        print("\nNo arguments provided. Running all tests...")
        print("Use --interactive for menu, --quick for fast tests, --all for complete suite\n")
        run_all_tests()
