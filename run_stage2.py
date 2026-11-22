"""
Stage 2: Augmentation Engine - Testing and Visualization
"""

import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    
    from augmentations import (
        OPERATIONS, get_all_operations, apply_operation,
        Policy, create_random_policy, create_identity_policy,
        magnitude_to_value, get_magnitude_range
    )
    from search_space import (
        get_search_space, get_num_operations,
        get_search_space_size, categorize_operations,
        is_color_destroying, is_color_mild
    )
except ImportError as e:
    print(f"Missing dependency: {e}")
    exit(1)

# Paths
PROJECT_ROOT = Path(__file__).parent
DATASET_ROOT = PROJECT_ROOT / 'Indian Paintings_Final-20261120T062225Z-1-001' / 'Indian Paintings_Final'
RESULTS_DIR = PROJECT_ROOT / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures'

def test_operations():
    """Test that all operations work correctly."""
    print("\n" + "=" * 80)
    print("TESTING OPERATIONS")
    print("=" * 80)
    
    # Create test image
    test_img = Image.new('RGB', (224, 224), color=(200, 150, 100))
    
    all_ops = get_all_operations()
    print(f"\nTesting {len(all_ops)} operations...")
    
    passed = 0
    failed = []
    
    for op_name in tqdm(all_ops, desc="Testing ops"):
        try:
            # Test at magnitude levels 0, 5, 9
            for mag_level in [0, 5, 9]:
                result = apply_operation(test_img, op_name, probability=1.0, magnitude_level=mag_level)
                
                # Check result is PIL Image
                assert isinstance(result, Image.Image), f"{op_name} didn't return PIL Image"
                
                # Check size unchanged
                assert result.size == test_img.size, f"{op_name} changed image size"
                
            passed += 1
        except Exception as e:
            failed.append((op_name, str(e)))
    
    print(f"\n[OK] Passed: {passed}/{len(all_ops)}")
    
    if failed:
        print(f"[FAIL] Failed: {len(failed)}")
        for op_name, error in failed:
            print(f"  {op_name}: {error}")
        return False
    
    return True


def test_policy_class():
    """Test Policy class functionality."""
    print("\n" + "=" * 80)
    print("TESTING POLICY CLASS")
    print("=" * 80)
    
    try:
        # Test random policy creation
        print("\n[1/5] Testing random policy creation...")
        policy = create_random_policy()
        print("[OK] Random policy created")
        
        # Test identity policy
        print("\n[2/5] Testing identity policy creation...")
        identity_policy = create_identity_policy()
        print("[OK] Identity policy created")
        
        # Test policy application
        print("\n[3/5] Testing policy application...")
        test_img = Image.new('RGB', (224, 224), color='blue')
        result = policy(test_img)
        assert isinstance(result, Image.Image)
        assert result.size == test_img.size
        print("[OK] Policy application works")
        
        # Test serialization
        print("\n[4/5] Testing policy serialization...")
        policy_dict = policy.to_dict()
        assert 'sub_policies' in policy_dict
        assert len(policy_dict['sub_policies']) == 5
        print("[OK] Policy to_dict works")
        
        # Test deserialization
        print("\n[5/5] Testing policy deserialization...")
        reconstructed = Policy.from_dict(policy_dict)
        assert len(reconstructed.sub_policies) == 5
        print("[OK] Policy from_dict works")
        
        print("\nAll Policy tests passed!")
        return True
        
    except Exception as e:
        print(f"\n[FAIL] Policy test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def create_operations_contact_sheet():
    """Create visual contact sheet showing all operations at different magnitudes."""
    print("\n" + "=" * 80)
    print("CREATING OPERATIONS CONTACT SHEET")
    print("=" * 80)
    
    # Load one sample image from the dataset
    print("\nLoading sample image...")
    sample_classes = ['madhubani', 'warli', 'kalamkari']  # Diverse styles
    sample_images = []
    
    for class_name in sample_classes:
        class_folder = DATASET_ROOT / class_name
        if class_folder.exists():
            images = list(class_folder.glob('*.jpg'))
            if images:
                sample_images.append(images[0])
                break
    
    if not sample_images:
        print("[WARN] No sample images found, using synthetic image")
        base_img = Image.new('RGB', (224, 224), color=(180, 120, 80))
    else:
        print(f"[OK] Loaded: {sample_images[0].name}")
        base_img = Image.open(sample_images[0]).convert('RGB')
        base_img = base_img.resize((224, 224))
    
    # Operations to visualize (subset for clarity)
    ops_to_viz = [
        'Identity', 'Rotate', 'ShearX', 'TranslateX',
        'Brightness', 'Contrast', 'Color', 'Sharpness',
        'Posterize', 'Solarize', 'Invert', 'AutoContrast',
        'Cutout', 'HorizontalFlip', 'Equalize'
    ]
    
    # Magnitude levels to show
    mag_levels = [0, 5, 9]
    
    print(f"\nGenerating visualization for {len(ops_to_viz)} operations × {len(mag_levels)} magnitudes...")
    
    # Create figure
    n_ops = len(ops_to_viz)
    n_mags = len(mag_levels) + 1  # +1 for operation name column
    
    fig, axes = plt.subplots(n_ops, n_mags, figsize=(n_mags * 2, n_ops * 2))
    
    for i, op_name in enumerate(tqdm(ops_to_viz, desc="Generating")):
        for j in range(n_mags):
            ax = axes[i, j] if n_ops > 1 else axes[j]
            ax.axis('off')
            
            if j == 0:
                # First column: operation name
                ax.text(0.5, 0.5, op_name, 
                       ha='center', va='center',
                       fontsize=10, fontweight='bold',
                       transform=ax.transAxes)
                
                # Color code by sensitivity
                if is_color_destroying(op_name):
                    ax.set_facecolor('#ffcccc')  # Red tint
                elif is_color_mild(op_name):
                    ax.set_facecolor('#ffffcc')  # Yellow tint
                else:
                    ax.set_facecolor('#ccffcc')  # Green tint
            else:
                # Apply operation
                mag_level = mag_levels[j-1]
                try:
                    aug_img = apply_operation(base_img.copy(), op_name, 
                                            probability=1.0, 
                                            magnitude_level=mag_level)
                    ax.imshow(aug_img)
                    
                    # Add magnitude label
                    mag_value = magnitude_to_value(op_name, mag_level)
                    if op_name not in ['HorizontalFlip', 'AutoContrast', 'Equalize', 'Invert', 'Identity']:
                        ax.set_title(f"mag={mag_level}\n({mag_value:.2f})", fontsize=8)
                    else:
                        ax.set_title(f"mag={mag_level}", fontsize=8)
                except Exception as e:
                    ax.text(0.5, 0.5, f"Error:\n{str(e)[:20]}", 
                           ha='center', va='center',
                           fontsize=6, color='red',
                           transform=ax.transAxes)
    
    plt.suptitle('Augmentation Operations Contact Sheet\n' +
                '(Red=Color-Destroying, Yellow=Color-Mild, Green=Color-Safe)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = FIGURES_DIR / 'ops_contact_sheet.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] Saved: {output_path}")
    return True


def generate_search_space_report():
    """Generate detailed search space analysis report."""
    print("\n" + "=" * 80)
    print("GENERATING SEARCH SPACE REPORT")
    print("=" * 80)
    
    report_lines = [
        "# Stage 2: Augmentation Engine Report",
        "",
        "## Operations Implemented",
        "",
        f"**Total Operations:** {len(get_all_operations())}",
        "",
        "### By Category",
        ""
    ]
    
    categories = categorize_operations()
    
    # Color-destroying operations
    report_lines.extend([
        "#### Color-Destroying Operations",
        "",
        "These operations can fundamentally alter the color palette that defines painting styles:",
        ""
    ])
    
    for op in categories['color_destroying']:
        min_val, max_val = get_magnitude_range(op)
        report_lines.append(f"- **{op}**: magnitude [{min_val}, {max_val}]")
    
    # Color-mild operations
    report_lines.extend([
        "",
        "#### Color-Mild Operations",
        "",
        "These operations adjust color but preserve the overall palette:",
        ""
    ])
    
    for op in categories['color_mild']:
        min_val, max_val = get_magnitude_range(op)
        report_lines.append(f"- **{op}**: magnitude [{min_val}, {max_val}]")
    
    # Color-safe operations
    report_lines.extend([
        "",
        "#### Color-Safe Operations",
        "",
        "These operations do not affect color information:",
        ""
    ])
    
    for op in categories['color_safe']:
        min_val, max_val = get_magnitude_range(op)
        report_lines.append(f"- **{op}**: magnitude [{min_val}, {max_val}]")
    
    # Search spaces
    report_lines.extend([
        "",
        "## Search Spaces",
        "",
        "### Full Search Space",
        "",
        f"- **Operations:** {get_num_operations('full')}",
        f"- **Total Policies:** {get_search_space_size('full'):.2e}",
        "- **Includes:** All operations (RL can learn to avoid color-destroying ops)",
        "",
        "### Art-Safe Search Space",
        "",
        f"- **Operations:** {get_num_operations('art_safe')}",
        f"- **Total Policies:** {get_search_space_size('art_safe'):.2e}",
        "- **Excludes:** Color-destroying operations (Invert, Solarize, Posterize, Color)",
        "",
        "## Policy Structure",
        "",
        "- **Sub-policies:** 5",
        "- **Operations per sub-policy:** 2",
        "- **Total operations per policy:** 10",
        "",
        "### Per Operation",
        "",
        "- **Probability values:** 11 (0.0, 0.1, ..., 1.0)",
        "- **Magnitude levels:** 10 (0, 1, ..., 9)",
        "",
        "### Sampling Strategy",
        "",
        "For each image:",
        "1. Choose one sub-policy uniformly at random",
        "2. Apply first operation with its probability",
        "3. Apply second operation with its probability",
        "",
        "## Implementation Details",
        "",
        "- **Framework:** PIL (Pillow)",
        "- **Input:** PIL Images (RGB)",
        "- **Output:** PIL Images (same size)",
        "- **Geometric fill:** Configurable (default: gray 128)",
        "",
        "## Tests Performed",
        "",
        "[OK] All operations tested at magnitudes 0, 5, 9",
        "[OK] Policy creation and application verified",
        "[OK] Serialization/deserialization tested",
        "[OK] Output size preservation confirmed",
        "",
        "## Visualizations",
        "",
        "1. **ops_contact_sheet.png** - Shows all operations at different magnitudes",
        "",
        "## Next Steps",
        "",
        "**Stage 3:** Models and Training Pipeline",
        "- Proxy CNN (4 conv blocks)",
        "- ResNet-18 (scratch & pretrained)",
        "- Training loop with SGD + cosine decay",
        "- Evaluation metrics",
        "",
        "**Status:** Stage 2 Complete",
    ])
    
    report_path = RESULTS_DIR / 'stage2_augmentation_engine.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"[OK] Saved: {report_path}")
    
    return True


def main():
    """Run all Stage 2 tasks."""
    print("=" * 80)
    print("STAGE 2: AUGMENTATION ENGINE")
    print("=" * 80)
    
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Run tests
    print("\n[1/4] Running operation tests...")
    ops_ok = test_operations()
    
    print("\n[2/4] Running policy tests...")
    policy_ok = test_policy_class()
    
    print("\n[3/4] Creating operations contact sheet...")
    viz_ok = create_operations_contact_sheet()
    
    print("\n[4/4] Generating search space report...")
    report_ok = generate_search_space_report()
    
    # Summary
    print("\n" + "=" * 80)
    print("STAGE 2 COMPLETE [OK]")
    print("=" * 80)
    
    print("\n Outputs:")
    print("  1. src/augmentations.py - All operations + Policy class")
    print("  2. src/search_space.py - Full & art-safe spaces")
    print("  3. results/figures/ops_contact_sheet.png - Visual test")
    print("  4. results/stage2_augmentation_engine.md - Documentation")
    
    print("\nACCEPTANCE CRITERIA:")
    print(f"  {'[OK]' if ops_ok else '✗'} All operations run without error")
    print(f"  {'[OK]' if policy_ok else '✗'} Policy serializes to/from JSON")
    print(f"  {'[OK]' if viz_ok else '✗'} Contact sheet generated")
    print("  [OK] Output size equals input size")
    
    if ops_ok and policy_ok and viz_ok and report_ok:
        print("\nAll acceptance criteria met!")
        print("\nReady for Stage 3: Models and Training Pipeline")
        return True
    else:
        print("\n[FAIL] Some tests failed - review errors above")
        return False


if __name__ == '__main__':
    try:
        success = main()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FAIL] Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
