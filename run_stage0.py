"""
Stage 0: Dataset Audit - Simplified Runner
"""

import os
import json
from pathlib import Path
from collections import defaultdict, Counter
import hashlib

try:
    import numpy as np
    import pandas as pd
    from PIL import Image
    import imagehash
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    from tqdm import tqdm
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Please install: pip install numpy pandas pillow imagehash matplotlib seaborn tqdm")
    exit(1)

# Dataset and output paths
DATASET_ROOT = Path(r'c:\Users\Himabindu\Desktop\RL_project\Indian Paintings_Final-20261120T062225Z-1-001\Indian Paintings_Final')
OUTPUT_DIR = Path(r'c:\Users\Himabindu\Desktop\RL_project\results')
FIGURES_DIR = OUTPUT_DIR / 'figures'

def main():
    """Run complete dataset audit."""
    
    # Create output directories
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    
    print("=" * 80)
    print("STAGE 0: DATASET AUDIT")
    print("=" * 80)
    print(f"\nDataset: {DATASET_ROOT}")
    print(f"Output: {OUTPUT_DIR}")
    
    # 1. Discover classes
    print("\n[1/8] Discovering classes...")
    class_folders = sorted([d for d in DATASET_ROOT.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_folders]
    num_classes = len(class_names)
    
    print(f"\nFound {num_classes} classes:")
    for i, name in enumerate(class_names, 1):
        print(f"  {i:2d}. {name}")
    
    # 2. Count images per class
    print("\n[2/8] Counting images per class...")
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    class_counts = {}
    all_images = []
    
    for class_folder in class_folders:
        class_name = class_folder.name
        images = [f for f in class_folder.iterdir() 
                 if f.suffix.lower() in image_extensions]
        class_counts[class_name] = len(images)
        all_images.extend([(class_name, img) for img in images])
    
    total_images = len(all_images)
    print(f"\nTotal images: {total_images}")
    for cls in class_names:
        print(f"  {cls:20s}: {class_counts[cls]:4d}")
    
    # 3. Inspect images
    print(f"\n[3/8] Inspecting {total_images} images...")
    image_data = []
    corrupt_files = []
    
    for class_name, img_path in tqdm(all_images, desc="Inspecting"):
        try:
            with Image.open(img_path) as img:
                image_data.append({
                    'path': str(img_path),
                    'class': class_name,
                    'format': img.format,
                    'mode': img.mode,
                    'width': img.width,
                    'height': img.height,
                    'valid': True
                })
        except Exception as e:
            corrupt_files.append({
                'path': str(img_path),
                'class': class_name,
                'error': str(e),
                'valid': False
            })
            image_data.append({
                'path': str(img_path),
                'class': class_name,
                'format': None,
                'mode': None,
                'width': None,
                'height': None,
                'valid': False
            })
    
    df = pd.DataFrame(image_data)
    valid_df = df[df['valid']]
    
    print(f"\nValid images: {len(valid_df)}")
    print(f"Corrupt files: {len(corrupt_files)}")
    
    if corrupt_files:
        print("\nCorrupt files:")
        for corrupt in corrupt_files[:5]:
            print(f"  - {Path(corrupt['path']).name}")
        if len(corrupt_files) > 5:
            print(f"  ... and {len(corrupt_files) - 5} more")
    
    # 4. Analyze properties
    print("\n[4/8] Analyzing image properties...")
    
    format_counts = valid_df['format'].value_counts()
    print("\nFormats:")
    for fmt, count in format_counts.items():
        print(f"  {fmt}: {count}")
    
    mode_counts = valid_df['mode'].value_counts()
    print("\nColor modes:")
    for mode, count in mode_counts.items():
        print(f"  {mode}: {count}")
    
    print(f"\nDimensions:")
    print(f"  Width:  min={valid_df['width'].min()}, max={valid_df['width'].max()}, mean={valid_df['width'].mean():.1f}")
    print(f"  Height: min={valid_df['height'].min()}, max={valid_df['height'].max()}, mean={valid_df['height'].mean():.1f}")
    
    # 5. Detect exact duplicates
    print("\n[5/8] Computing MD5 hashes...")
    file_hashes = {}
    for path in tqdm(valid_df['path'].values, desc="Hashing"):
        try:
            with open(path, 'rb') as f:
                file_hashes[path] = hashlib.md5(f.read()).hexdigest()
        except:
            pass
    
    hash_to_files = defaultdict(list)
    for path, h in file_hashes.items():
        hash_to_files[h].append(path)
    
    exact_duplicates = {h: files for h, files in hash_to_files.items() if len(files) > 1}
    print(f"Exact duplicates: {len(exact_duplicates)} groups")
    
    # 6. Detect near-duplicates with pHash
    print("\n[6/8] Computing perceptual hashes...")
    phashes = {}
    for path in tqdm(valid_df['path'].values, desc="pHash"):
        try:
            img = Image.open(path)
            phashes[path] = str(imagehash.phash(img))
        except:
            pass
    
    print("Finding near-duplicates (Hamming distance ≤ 5)...")
    near_duplicate_groups = []
    processed = set()
    
    phash_list = list(phashes.items())
    for i, (path1, hash1) in enumerate(tqdm(phash_list, desc="Comparing")):
        if path1 in processed:
            continue
        
        group = [path1]
        h1 = imagehash.hex_to_hash(hash1)
        
        for path2, hash2 in phash_list[i+1:]:
            if path2 in processed:
                continue
            
            h2 = imagehash.hex_to_hash(hash2)
            if h1 - h2 <= 5:
                group.append(path2)
                processed.add(path2)
        
        if len(group) > 1:
            near_duplicate_groups.append(group)
            processed.update(group)
    
    print(f"Near-duplicates: {len(near_duplicate_groups)} groups, {sum(len(g) for g in near_duplicate_groups)} files")
    
    # 7. Check for existing splits
    print("\n[7/8] Checking for existing splits...")
    has_split = any(d.name in ['train', 'val', 'validation', 'test'] 
                    for d in DATASET_ROOT.iterdir() if d.is_dir())
    print(f"Existing split: {'Yes' if has_split else 'No'}")
    
    # 8. Check GPU
    print("\n[8/8] Checking GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✓ GPU: {gpu_name} ({gpu_mem:.2f} GB)")
        else:
            print("⚠️  No GPU - recommend: image size 64x64, iterations 30, K=6")
    except:
        print("⚠️  PyTorch not installed")
    
    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    # Class histogram
    print("\n[1/3] Class distribution histogram...")
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("husl", num_classes)
    ax.bar(class_names, [class_counts[c] for c in class_names], color=colors)
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Number of Images', fontsize=12)
    ax.set_title('Image Distribution Across Classes', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'class_histogram.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: class_histogram.png")
    
    # Size scatter
    print("\n[2/3] Image size scatter plot...")
    fig, ax = plt.subplots(figsize=(10, 8))
    for cls in class_names:
        cls_df = valid_df[valid_df['class'] == cls]
        ax.scatter(cls_df['width'], cls_df['height'], alpha=0.5, s=20, label=cls)
    ax.set_xlabel('Width (pixels)', fontsize=12)
    ax.set_ylabel('Height (pixels)', fontsize=12)
    ax.set_title('Image Dimensions Distribution', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'image_size_scatter.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: image_size_scatter.png")
    
    # Sample grid
    print("\n[3/3] Sample image grid...")
    samples_per_class = 5
    fig, axes = plt.subplots(num_classes, samples_per_class,
                             figsize=(samples_per_class * 2, num_classes * 2))
    
    for i, cls in enumerate(class_names):
        cls_imgs = valid_df[valid_df['class'] == cls]
        samples = cls_imgs.sample(min(samples_per_class, len(cls_imgs)))['path'].values
        
        for j in range(samples_per_class):
            ax = axes[i, j]
            
            if j < len(samples):
                img = Image.open(samples[j])
                ax.imshow(img)
                ax.axis('off')
                if j == 0:
                    ax.set_title(cls, fontsize=10, fontweight='bold', loc='left')
            else:
                ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'sample_grid.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: sample_grid.png")
    
    # Save report
    print("\n" + "=" * 80)
    print("SAVING REPORT")
    print("=" * 80)
    
    report_lines = [
        "# Stage 0: Dataset Audit Report",
        "",
        "## Summary",
        "",
        f"- **Classes:** {num_classes}",
        f"- **Total Images:** {total_images}",
        f"- **Valid Images:** {len(valid_df)}",
        f"- **Corrupt Files:** {len(corrupt_files)}",
        "",
        "## Classes and Counts",
        "",
        "| # | Class | Count |",
        "|---|-------|-------|",
    ]
    
    for i, cls in enumerate(class_names, 1):
        report_lines.append(f"| {i} | {cls} | {class_counts[cls]} |")
    
    report_lines.extend([
        "",
        "## Image Properties",
        "",
        f"**Formats:** {dict(format_counts)}",
        "",
        f"**Color Modes:** {dict(mode_counts)}",
        "",
        f"**Dimensions:**",
        f"- Width: {valid_df['width'].min()}-{valid_df['width'].max()} (mean: {valid_df['width'].mean():.1f})",
        f"- Height: {valid_df['height'].min()}-{valid_df['height'].max()} (mean: {valid_df['height'].mean():.1f})",
        "",
        "## Duplicates",
        "",
        f"- **Exact duplicates:** {len(exact_duplicates)} groups",
        f"- **Near-duplicates:** {len(near_duplicate_groups)} groups, {sum(len(g) for g in near_duplicate_groups)} total files",
        "",
        "## Next Steps",
        "",
        "1. Clean and deduplicate dataset",
        "2. Create stratified 70/15/15 splits (seed 42)",
        "3. Create small-data subsets (10, 20, 50 per class)",
        "4. Compute normalization statistics",
        "",
        "## Acceptance Criteria",
        "",
        f"- ✓ All {total_images} images inspected",
        f"- ✓ {num_classes} classes confirmed",
        "- ✓ Duplicates detected and grouped",
        "- ✓ Visualizations generated",
        "",
        "**Status: Stage 0 Complete - Awaiting confirmation to proceed to Stage 1**",
    ])
    
    report_path = OUTPUT_DIR / 'stage0_dataset_audit.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"\n✓ Report: {report_path}")
    
    # Save metadata (convert numpy types to Python types)
    metadata = {
        'num_classes': int(num_classes),
        'class_names': list(class_names),
        'class_counts': {k: int(v) for k, v in class_counts.items()},
        'total_images': int(total_images),
        'valid_images': int(len(valid_df)),
        'corrupt_files': int(len(corrupt_files)),
        'exact_duplicate_groups': int(len(exact_duplicates)),
        'near_duplicate_groups': int(len(near_duplicate_groups)),
        'formats': {str(k): int(v) for k, v in format_counts.items()},
        'color_modes': {str(k): int(v) for k, v in mode_counts.items()},
        'dimensions': {
            'width': {
                'min': int(valid_df['width'].min()),
                'max': int(valid_df['width'].max()),
                'mean': float(valid_df['width'].mean())
            },
            'height': {
                'min': int(valid_df['height'].min()),
                'max': int(valid_df['height'].max()),
                'mean': float(valid_df['height'].mean())
            }
        }
    }
    
    metadata_path = OUTPUT_DIR / 'stage0_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata: {metadata_path}")
    
    # Save duplicate groups
    if near_duplicate_groups:
        dup_path = OUTPUT_DIR / 'near_duplicate_groups.json'
        with open(dup_path, 'w') as f:
            json.dump(near_duplicate_groups, f, indent=2)
        print(f"✓ Duplicates: {dup_path}")
    
    print("\n" + "=" * 80)
    print("STAGE 0 COMPLETE ✓")
    print("=" * 80)
    print("\n📋 Outputs:")
    print(f"  1. {report_path.name}")
    print(f"  2. figures/class_histogram.png")
    print(f"  3. figures/image_size_scatter.png")
    print(f"  4. figures/sample_grid.png")
    print(f"  5. {metadata_path.name}")
    if near_duplicate_groups:
        print(f"  6. near_duplicate_groups.json")
    
    print("\n✅ ACCEPTANCE CRITERIA MET:")
    print(f"  ✓ {total_images} images inspected")
    print(f"  ✓ {num_classes} classes confirmed")
    print(f"  ✓ {len(near_duplicate_groups)} duplicate groups found")
    print(f"  ✓ 3 visualizations generated")
    
    print("\n⏸️  Awaiting user confirmation to proceed to Stage 1")
    
    return metadata


if __name__ == '__main__':
    try:
        metadata = main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
