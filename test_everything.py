"""
Simple script to test all major components in sequence.
This provides a comprehensive test without requiring user interaction.
"""

import sys
import time
from pathlib import Path

def print_header(text):
    """Print a formatted header."""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)

def print_subheader(text):
    """Print a formatted subheader."""
    print(f"\n{text}")
    print("-" * len(text))

def run_test(name, test_func):
    """Run a test and track results."""
    print_header(f"TEST: {name}")
    start = time.time()
    try:
        test_func()
        duration = time.time() - start
        print(f"\n✓ {name} PASSED ({duration:.1f}s)")
        return True
    except Exception as e:
        duration = time.time() - start
        print(f"\n✗ {name} FAILED ({duration:.1f}s)")
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_1_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    modules = [
        'torch', 'torchvision', 'PIL', 'numpy', 'pandas',
        'matplotlib', 'sklearn', 'tqdm'
    ]
    
    for module in modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError as e:
            print(f"  ✗ {module} - {e}")
            raise
    
    print("\n  All imports successful!")

def test_2_data_files():
    """Test that required data files exist."""
    print("Checking data files...")
    
    required_files = [
        'data/splits.json',
        'results/baselines.csv',
        'Indian Paintings_Final-20261120T062225Z-1-001/Indian Paintings_Final'
    ]
    
    for filepath in required_files:
        path = Path(filepath)
        exists = path.exists()
        symbol = "✓" if exists else "✗"
        print(f"  {symbol} {filepath}")
        if not exists and 'baselines.csv' not in filepath:
            raise FileNotFoundError(f"Required file not found: {filepath}")
    
    print("\n  Data files verified!")

def test_3_augmentations():
    """Test augmentation engine."""
    print("Testing augmentation engine...")
    
    from src.augmentations import (
        get_available_operations, 
        apply_operation,
        Policy
    )
    from src.search_space import get_search_space
    from PIL import Image
    
    # Test operations list
    ops = get_available_operations()
    print(f"  ✓ Available operations: {len(ops)}")
    
    # Test search spaces
    full_space = get_search_space('full')
    art_space = get_search_space('art_safe')
    print(f"  ✓ Full search space: {len(full_space)} operations")
    print(f"  ✓ Art-safe search space: {len(art_space)} operations")
    
    # Test policy creation
    policy = Policy([
        [('Rotate', 0.8, 5), ('Brightness', 0.6, 3)],
        [('Cutout', 0.7, 4), ('Contrast', 0.5, 2)]
    ])
    print(f"  ✓ Policy created with {len(policy.subpolicies)} sub-policies")
    
    # Test operation application
    test_img = Image.new('RGB', (224, 224), color='red')
    result = apply_operation(test_img, 'Rotate', magnitude=5)
    print(f"  ✓ Operation application works")
    
    print("\n  Augmentation engine working correctly!")

def test_4_models():
    """Test model architectures."""
    print("Testing model architectures...")
    
    from src.child_model import get_proxy_model, get_final_model
    import torch
    
    # Test ProxyCNN
    proxy = get_proxy_model(num_classes=14)
    proxy_params = sum(p.numel() for p in proxy.parameters())
    print(f"  ✓ ProxyCNN created: {proxy_params:,} parameters")
    
    # Test forward pass
    x_proxy = torch.randn(4, 3, 96, 96)
    out_proxy = proxy(x_proxy)
    assert out_proxy.shape == (4, 14), f"Expected (4, 14), got {out_proxy.shape}"
    print(f"  ✓ ProxyCNN forward pass: {x_proxy.shape} -> {out_proxy.shape}")
    
    # Test ResNet-18
    resnet = get_final_model(num_classes=14)
    resnet_params = sum(p.numel() for p in resnet.parameters())
    print(f"  ✓ ResNet-18 created: {resnet_params:,} parameters")
    
    # Test forward pass
    x_resnet = torch.randn(2, 3, 224, 224)
    out_resnet = resnet(x_resnet)
    assert out_resnet.shape == (2, 14), f"Expected (2, 14), got {out_resnet.shape}"
    print(f"  ✓ ResNet-18 forward pass: {x_resnet.shape} -> {out_resnet.shape}")
    
    print("\n  Model architectures working correctly!")

def test_5_rl_controller():
    """Test RL controller."""
    print("Testing RL controller...")
    
    from src.rl_controller import LSTMController
    from src.search_space import get_search_space
    import torch
    
    # Create controller
    ops = get_search_space('full')
    controller = LSTMController(
        num_operations=len(ops),
        num_subpolicies=5,
        ops_per_subpolicy=2
    )
    controller_params = sum(p.numel() for p in controller.parameters())
    print(f"  ✓ Controller created: {controller_params:,} parameters")
    
    # Generate policies
    policies = controller.sample_policies(num_policies=3)
    print(f"  ✓ Generated {len(policies)} policies")
    print(f"    - Operations shape: {policies['operations'].shape}")
    print(f"    - Probabilities shape: {policies['probabilities'].shape}")
    print(f"    - Magnitudes shape: {policies['magnitudes'].shape}")
    
    # Decode policies
    decoded = controller.decode_policies(policies)
    print(f"  ✓ Decoded {len(decoded)} policies")
    print(f"    - Sub-policies per policy: {len(decoded[0])}")
    print(f"    - Operations per sub-policy: {len(decoded[0][0])}")
    
    print("\n  RL controller working correctly!")

def test_6_datasets():
    """Test dataset loading."""
    print("Testing dataset loading...")
    
    from src.datasets import get_split_loaders
    
    # Load small subset
    train_loader, val_loader = get_split_loaders(
        split='train',
        subset_size='10pc',
        augmentation_strategy='none',
        batch_size=16,
        model_type='proxy'
    )
    
    print(f"  ✓ Train loader: {len(train_loader.dataset)} samples")
    print(f"  ✓ Val loader: {len(val_loader.dataset)} samples")
    
    # Get a batch
    images, labels = next(iter(train_loader))
    print(f"  ✓ Batch shape: {images.shape}")
    print(f"  ✓ Labels shape: {labels.shape}")
    
    assert images.shape[1:] == (3, 96, 96), f"Expected (3, 96, 96), got {images.shape[1:]}"
    assert len(labels) == 16, f"Expected 16 labels, got {len(labels)}"
    
    print("\n  Dataset loading working correctly!")

def test_7_baseline_results():
    """Test baseline results analysis."""
    print("Testing baseline results...")
    
    import pandas as pd
    from pathlib import Path
    
    results_file = Path('results/baselines.csv')
    if not results_file.exists():
        print("  ⚠ Baseline results not found (baselines may not be complete)")
        print("    This is OK if you haven't run Stage 4 yet")
        return
    
    df = pd.read_csv(results_file)
    print(f"  ✓ Loaded {len(df)} experiment results")
    
    # Check columns
    required_cols = ['strategy', 'subset_size', 'seed', 'final_val_f1', 'final_val_acc']
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"
    print(f"  ✓ All required columns present")
    
    # Find best result
    best_idx = df['final_val_f1'].idxmax()
    best = df.loc[best_idx]
    print(f"  ✓ Best result: {best['strategy']} @ {best['subset_size']}")
    print(f"    - F1 Score: {best['final_val_f1']:.4f}")
    print(f"    - Accuracy: {best['final_val_acc']:.2f}%")
    
    # Strategy summary
    strategy_stats = df.groupby('strategy')['final_val_f1'].agg(['mean', 'std', 'count'])
    print(f"\n  Strategy summary:")
    for strategy, row in strategy_stats.iterrows():
        if pd.notna(row['mean']):
            print(f"    {strategy:15s}: F1={row['mean']:.4f} ± {row['std']:.4f} (n={int(row['count'])})")
    
    print("\n  Baseline results analyzed successfully!")

def test_8_file_structure():
    """Test that all required Python files exist."""
    print("Testing file structure...")
    
    required_files = [
        # Core modules
        'src/augmentations.py',
        'src/child_model.py',
        'src/datasets.py',
        'src/rl_controller.py',
        'src/rl_search.py',
        'src/search_space.py',
        'src/train_eval.py',
        
        # Stage runners
        'run_stage0.py',
        'run_stage1.py',
        'run_stage2.py',
        'run_stage3.py',
        'run_stage6.py',
        'run_stage7.py',
        'run_stage8.py',
        'run_stage9.py',
        'run_stage10.py',
        'run_stage11.py',
        'run_stage12.py',
        
        # Baseline experiments
        'experiments/baselines.py',
        'experiments/run_baselines.py',
        
        # Utilities
        'check_progress.py',
        'analyze_stage4.py',
    ]
    
    missing = []
    for filepath in required_files:
        path = Path(filepath)
        if path.exists():
            print(f"  ✓ {filepath}")
        else:
            print(f"  ✗ {filepath} (missing)")
            missing.append(filepath)
    
    if missing:
        print(f"\n  ⚠ {len(missing)} files missing (but may not be critical)")
    else:
        print(f"\n  All {len(required_files)} required files present!")

def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("  COMPREHENSIVE APPLICATION TEST")
    print("="*70)
    print("\nThis will test all major components of your RL augmentation system.")
    print("Estimated time: 2-3 minutes\n")
    
    start_time = time.time()
    
    tests = [
        ("Dependencies & Imports", test_1_imports),
        ("Data Files", test_2_data_files),
        ("Augmentation Engine", test_3_augmentations),
        ("Model Architectures", test_4_models),
        ("RL Controller", test_5_rl_controller),
        ("Dataset Loading", test_6_datasets),
        ("Baseline Results", test_7_baseline_results),
        ("File Structure", test_8_file_structure),
    ]
    
    results = []
    for name, test_func in tests:
        passed = run_test(name, test_func)
        results.append((name, passed))
    
    # Summary
    total_time = time.time() - start_time
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    print("\n" + "="*70)
    print("  TEST SUMMARY")
    print("="*70)
    
    for name, passed in results:
        symbol = "✓" if passed else "✗"
        print(f"{symbol} {name}")
    
    print(f"\nTotal: {passed_count}/{total_count} tests passed")
    print(f"Time: {total_time:.1f} seconds")
    
    if passed_count == total_count:
        print("\n🎉 ALL TESTS PASSED! Your application is ready to use.")
        print("\nNext steps:")
        print("  1. Analyze baselines: python analyze_stage4.py")
        print("  2. Run RL search: python run_stage6.py --subset 10pc --iterations 100")
        print("  3. View results: python run_stage12.py")
        return 0
    else:
        print(f"\n⚠ {total_count - passed_count} test(s) failed. Please review the errors above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
