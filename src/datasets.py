"""
Dataset utilities for Indian Paintings.
"""

import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class IndianPaintingsDataset(Dataset):
    """Indian Paintings dataset.
    
    Loads images from split JSON files.
    """
    
    def __init__(self, split_file, transform=None, return_path=False):
        """Initialize dataset.
        
        Args:
            split_file: Path to split JSON file
            transform: Transform to apply to images
            return_path: If True, return (image, label, path) instead of (image, label)
        """
        with open(split_file, 'r') as f:
            self.data = json.load(f)
        
        self.transform = transform
        self.return_path = return_path
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        img_path = item['path']
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            # If image fails to load, return a blank image
            print(f"Warning: Failed to load {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='gray')
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        label = item['class_idx']
        
        if self.return_path:
            return image, label, img_path
        else:
            return image, label


def get_transforms(image_size=96, mode='train', mean=None, std=None, augmentation_policy=None):
    """Get image transforms.
    
    Args:
        image_size: Target image size
        mode: 'train' or 'eval'
        mean: Normalization mean (defaults to ImageNet)
        std: Normalization std (defaults to ImageNet)
        augmentation_policy: Policy object for augmentation (train only)
        
    Returns:
        torchvision.transforms.Compose
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]  # ImageNet default
    if std is None:
        std = [0.229, 0.224, 0.225]    # ImageNet default
    
    if mode == 'train':
        transform_list = []
        
        # Resize
        transform_list.append(transforms.Resize(image_size))
        
        # Apply augmentation policy if provided
        if augmentation_policy is not None:
            transform_list.append(transforms.Lambda(lambda img: augmentation_policy(img)))
        
        # Random crop
        transform_list.append(transforms.RandomCrop(image_size, padding=int(image_size * 0.125)))
        
        # To tensor and normalize
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        
    else:  # eval/test
        transform_list = [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ]
    
    return transforms.Compose(transform_list)


def get_dataloader(split_file, batch_size=64, shuffle=True, num_workers=0,
                   image_size=96, mode='train', mean=None, std=None,
                   augmentation_policy=None, pin_memory=False):
    """Create data loader.
    
    Args:
        split_file: Path to split JSON file
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        image_size: Target image size
        mode: 'train' or 'eval'
        mean: Normalization mean
        std: Normalization std
        augmentation_policy: Policy for augmentation (train only)
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        DataLoader
    """
    transform = get_transforms(
        image_size=image_size,
        mode=mode,
        mean=mean,
        std=std,
        augmentation_policy=augmentation_policy
    )
    
    dataset = IndianPaintingsDataset(split_file, transform=transform)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )


def get_class_names(split_file):
    """Extract class names from split file.
    
    Returns:
        List of unique class names sorted by class_idx
    """
    with open(split_file, 'r') as f:
        data = json.load(f)
    
    # Build class_idx -> class_name mapping
    class_map = {}
    for item in data:
        class_map[item['class_idx']] = item['class']
    
    # Sort by class_idx
    class_names = [class_map[i] for i in sorted(class_map.keys())]
    
    return class_names


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    
    print("=" * 80)
    print("TESTING DATASET UTILITIES")
    print("=" * 80)
    
    # Paths
    project_root = Path(__file__).parent.parent
    splits_dir = project_root / 'data' / 'splits'
    
    # Test loading splits
    print("\n[1/4] Testing split loading...")
    train_file = splits_dir / 'train_subset_10pc.json'
    
    if not train_file.exists():
        print(f"  [SKIP] Split file not found: {train_file}")
        print("  Run Stage 1 first to create splits")
        exit(0)
    
    dataset = IndianPaintingsDataset(train_file)
    print(f"  Dataset size: {len(dataset)}")
    print(f"  [OK] Split loaded")
    
    # Test class names
    print("\n[2/4] Testing class name extraction...")
    class_names = get_class_names(train_file)
    print(f"  Classes: {len(class_names)}")
    print(f"  First 3: {class_names[:3]}")
    print(f"  [OK] Class names extracted")
    
    # Test transforms
    print("\n[3/4] Testing transforms...")
    transform_train = get_transforms(image_size=96, mode='train')
    transform_eval = get_transforms(image_size=96, mode='eval')
    print(f"  Train transforms: {len(transform_train.transforms)} steps")
    print(f"  Eval transforms: {len(transform_eval.transforms)} steps")
    print(f"  [OK] Transforms created")
    
    # Test dataloader
    print("\n[4/4] Testing dataloader...")
    loader = get_dataloader(
        train_file,
        batch_size=16,
        shuffle=True,
        num_workers=0,
        image_size=96,
        mode='train'
    )
    
    # Get one batch
    for images, labels in loader:
        print(f"  Batch images shape: {images.shape}")
        print(f"  Batch labels shape: {labels.shape}")
        print(f"  Labels range: [{labels.min()}, {labels.max()}]")
        break
    
    print(f"  [OK] Dataloader works")
    
    print("\n[OK] All dataset tests passed!")
