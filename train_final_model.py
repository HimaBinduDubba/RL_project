"""
Train Final Production Model
Using best strategy from baseline experiments: no augmentation
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
import time
from sklearn.metrics import f1_score, classification_report
import sys

print("="*80)
print("TRAINING FINAL PRODUCTION MODEL")
print("="*80)
print("\nStrategy: No augmentation (best from baseline experiments)")
print("Model: ResNet-18 (11.2M parameters)")
print("Data: Full training set (1,960 images)")
print("Epochs: 30")
print("="*80)

SPLIT_DIR = Path("data/splits")
RESULTS_DIR = Path("results/final_model")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

class IndianPaintingsDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

# Load data
print("\n📂 Loading data...")
with open(SPLIT_DIR / "train.json") as f:
    train_data = json.load(f)
with open(SPLIT_DIR / "val.json") as f:
    val_data = json.load(f)

train_paths = [item['path'] for item in train_data]
train_labels = [item['class_idx'] for item in train_data]
val_paths = [item['path'] for item in val_data]
val_labels = [item['class_idx'] for item in val_data]
num_classes = 14

print(f"   ✓ Train: {len(train_paths)} images")
print(f"   ✓ Val: {len(val_paths)} images")
print(f"   ✓ Classes: {num_classes}")

# Transforms (no augmentation - baseline strategy)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Create datasets
train_dataset = IndianPaintingsDataset(train_paths, train_labels, train_transform)
val_dataset = IndianPaintingsDataset(val_paths, val_labels, val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

# Create model
print("\n🤖 Creating ResNet-18 model...")
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)

total_params = sum(p.numel() for p in model.parameters())
print(f"   ✓ Total parameters: {total_params:,}")

# Training setup
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

# Training
print("\n🚀 Starting training...")
print("="*80)

best_f1 = 0.0
history = []

for epoch in range(1, 31):
    epoch_start = time.time()
    
    # Train
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
    
    train_acc = 100.0 * train_correct / train_total
    train_loss = train_loss / len(train_loader)
    
    # Validate
    model.eval()
    val_preds = []
    val_true = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            val_preds.extend(predicted.cpu().numpy())
            val_true.extend(labels.cpu().numpy())
    
    val_acc = 100.0 * sum([p == t for p, t in zip(val_preds, val_true)]) / len(val_true)
    val_f1 = f1_score(val_true, val_preds, average='macro')
    
    epoch_time = time.time() - epoch_start
    
    print(f"Epoch {epoch:2d}/30 | Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Val F1: {val_f1:.4f} | Time: {epoch_time:.1f}s")
    sys.stdout.flush()
    
    # Save best model
    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), RESULTS_DIR / "best_model.pth")
        print(f"   🌟 NEW BEST F1: {best_f1:.4f}")
        sys.stdout.flush()
    
    # Update scheduler
    scheduler.step(val_f1)
    
    history.append({
        'epoch': epoch,
        'train_loss': train_loss,
        'train_acc': train_acc,
        'val_acc': val_acc,
        'val_f1': val_f1
    })

print("\n" + "="*80)
print("✅ TRAINING COMPLETED!")
print("="*80)
print(f"\n🏆 Best Validation F1: {best_f1:.4f}")
print(f"   Baseline F1: 0.5756")

if best_f1 > 0.5756:
    improvement = ((best_f1 - 0.5756) / 0.5756) * 100
    print(f"   ✅ Improved by +{improvement:.1f}%")
else:
    print(f"   Similar to baseline")

print(f"\n💾 Model saved to: {RESULTS_DIR}/best_model.pth")

# Save history
with open(RESULTS_DIR / "training_history.json", 'w') as f:
    json.dump(history, f, indent=2)

print("="*80)
