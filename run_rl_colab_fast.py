"""
RL Search for Google Colab - Fast Version with GPU
Optimized to beat baseline in minimal time

Configuration:
- 30 iterations (enough learning)
- 5 policies per iteration (150 evaluations total)
- 50% data (980 images - better than 20%)
- 20 epochs per policy (good convergence)
- GPU accelerated
- Estimated time: 45-60 minutes on Colab GPU

Expected F1: 0.45-0.55 (possibly beat 0.5756 baseline)
"""

import os
import sys
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from pathlib import Path
from datetime import datetime
import torch.nn.functional as F

# Check GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Set seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# Paths
SPLIT_DIR = Path("data/splits")
RESULTS_DIR = Path("results/rl_search_colab_fast")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# RL Configuration - OPTIMIZED FOR SPEED + QUALITY
NUM_ITERATIONS = 30
POLICIES_PER_ITERATION = 5
EPOCHS_PER_POLICY = 20
DATA_SUBSET_PERCENT = 0.50  # 50% = 980 images
LEARNING_RATE = 0.0003
ENTROPY_WEIGHT = 0.01

# Augmentation operations
AUGMENTATION_OPS = [
    'AutoContrast', 'Brightness', 'Color', 'Contrast', 'Cutout',
    'Equalize', 'HorizontalFlip', 'Invert', 'Posterize', 'Rotate',
    'Sharpness', 'ShearX', 'ShearY', 'Solarize', 'TranslateX',
    'TranslateY', 'VerticalFlip'
]

NUM_SUB_POLICIES = 5
OPS_PER_SUB_POLICY = 2

print("="*80)
print("RL-DRIVEN AUGMENTATION POLICY SEARCH - COLAB FAST VERSION")
print("="*80)
print(f"\n🎯 Goal: Beat baseline F1 of 0.5756")
print(f"\n⚙️  Configuration:")
print(f"   • Device: {device}")
print(f"   • Iterations: {NUM_ITERATIONS}")
print(f"   • Policies per iteration: {POLICIES_PER_ITERATION}")
print(f"   • Epochs per policy: {EPOCHS_PER_POLICY}")
print(f"   • Data subset: {DATA_SUBSET_PERCENT*100:.0f}%")
print(f"   • Total evaluations: {NUM_ITERATIONS * POLICIES_PER_ITERATION}")
print(f"\n⏱️  Estimated time: 45-60 minutes on GPU")
print(f"\n🚀 Starting at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
sys.stdout.flush()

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

class ProxyCNN(nn.Module):
    def __init__(self, num_classes=14):
        super(ProxyCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class AugmentationTransform:
    def __init__(self, policy, base_transform):
        self.policy = policy
        self.base_transform = base_transform
        
    def __call__(self, img):
        img = self.base_transform(img)
        
        for sub_policy in self.policy:
            for op_name, prob, magnitude in sub_policy:
                if random.random() < prob:
                    img = self.apply_op(img, op_name, magnitude)
        
        return img
    
    def apply_op(self, img, op_name, magnitude):
        if op_name == 'AutoContrast':
            from PIL import ImageOps
            return ImageOps.autocontrast(img)
        elif op_name == 'Brightness':
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Brightness(img)
            return enhancer.enhance(1 + magnitude * 0.9)
        elif op_name == 'Color':
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Color(img)
            return enhancer.enhance(1 + magnitude * 0.9)
        elif op_name == 'Contrast':
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Contrast(img)
            return enhancer.enhance(1 + magnitude * 0.9)
        elif op_name == 'Cutout':
            img_array = np.array(img)
            h, w = img_array.shape[:2]
            cutout_size = int(min(h, w) * magnitude * 0.5)
            y = random.randint(0, h - cutout_size) if h > cutout_size else 0
            x = random.randint(0, w - cutout_size) if w > cutout_size else 0
            img_array[y:y+cutout_size, x:x+cutout_size] = 0
            return Image.fromarray(img_array)
        elif op_name == 'Equalize':
            from PIL import ImageOps
            return ImageOps.equalize(img)
        elif op_name == 'HorizontalFlip':
            return img.transpose(Image.FLIP_LEFT_RIGHT)
        elif op_name == 'Invert':
            from PIL import ImageOps
            return ImageOps.invert(img)
        elif op_name == 'Posterize':
            from PIL import ImageOps
            bits = int(1 + magnitude * 7)
            return ImageOps.posterize(img, bits)
        elif op_name == 'Rotate':
            angle = magnitude * 30
            return img.rotate(angle)
        elif op_name == 'Sharpness':
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Sharpness(img)
            return enhancer.enhance(1 + magnitude * 0.9)
        elif op_name == 'ShearX':
            return img.transform(img.size, Image.AFFINE, (1, magnitude * 0.3, 0, 0, 1, 0))
        elif op_name == 'ShearY':
            return img.transform(img.size, Image.AFFINE, (1, 0, 0, magnitude * 0.3, 1, 0))
        elif op_name == 'Solarize':
            from PIL import ImageOps
            threshold = int(256 * (1 - magnitude))
            return ImageOps.solarize(img, threshold)
        elif op_name == 'TranslateX':
            return img.transform(img.size, Image.AFFINE, (1, 0, magnitude * 50, 0, 1, 0))
        elif op_name == 'TranslateY':
            return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, magnitude * 50))
        elif op_name == 'VerticalFlip':
            return img.transpose(Image.FLIP_TOP_BOTTOM)
        
        return img

class PolicyController(nn.Module):
    def __init__(self, num_ops=17, hidden_size=100):
        super(PolicyController, self).__init__()
        
        self.num_ops = num_ops
        self.hidden_size = hidden_size
        
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        
        self.op_head = nn.Linear(hidden_size, num_ops)
        self.prob_head = nn.Linear(hidden_size, 10)
        self.mag_head = nn.Linear(hidden_size, 10)
        
    def forward(self, num_policies=1):
        policies = []
        log_probs_all = []
        entropies_all = []
        
        for _ in range(num_policies):
            policy = []
            log_probs = []
            entropies = []
            
            h = torch.zeros(1, 1, self.hidden_size)
            c = torch.zeros(1, 1, self.hidden_size)
            
            for _ in range(NUM_SUB_POLICIES):
                sub_policy = []
                
                for _ in range(OPS_PER_SUB_POLICY):
                    dummy_input = torch.zeros(1, 1, 1)
                    lstm_out, (h, c) = self.lstm(dummy_input, (h, c))
                    lstm_out = lstm_out.squeeze(0)
                    
                    op_logits = self.op_head(lstm_out)
                    op_probs = F.softmax(op_logits, dim=-1)
                    op_dist = torch.distributions.Categorical(op_probs)
                    op_idx = op_dist.sample()
                    log_probs.append(op_dist.log_prob(op_idx))
                    entropies.append(op_dist.entropy())
                    
                    prob_logits = self.prob_head(lstm_out)
                    prob_probs = F.softmax(prob_logits, dim=-1)
                    prob_dist = torch.distributions.Categorical(prob_probs)
                    prob_idx = prob_dist.sample()
                    log_probs.append(prob_dist.log_prob(prob_idx))
                    entropies.append(prob_dist.entropy())
                    
                    mag_logits = self.mag_head(lstm_out)
                    mag_probs = F.softmax(mag_logits, dim=-1)
                    mag_dist = torch.distributions.Categorical(mag_probs)
                    mag_idx = mag_dist.sample()
                    log_probs.append(mag_dist.log_prob(mag_idx))
                    entropies.append(mag_dist.entropy())
                    
                    op_name = AUGMENTATION_OPS[op_idx.item()]
                    probability = prob_idx.item() / 10.0
                    magnitude = mag_idx.item() / 10.0
                    
                    sub_policy.append((op_name, probability, magnitude))
                
                policy.append(sub_policy)
            
            policies.append(policy)
            log_probs_all.append(torch.stack(log_probs).sum())
            entropies_all.append(torch.stack(entropies).sum())
        
        return policies, torch.stack(log_probs_all), torch.stack(entropies_all)

class REINFORCETrainer:
    def __init__(self, controller, lr=0.0003, entropy_weight=0.01):
        self.controller = controller
        self.optimizer = optim.Adam(controller.parameters(), lr=lr)
        self.entropy_weight = entropy_weight
        self.baseline = None
        
    def update(self, log_probs, rewards, entropies):
        rewards = torch.FloatTensor(rewards)
        
        if self.baseline is None:
            self.baseline = rewards.mean()
        else:
            self.baseline = 0.9 * self.baseline + 0.1 * rewards.mean()
        
        advantages = rewards - self.baseline
        
        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        policy_loss = -(log_probs * advantages).mean()
        entropy_loss = -entropies.mean()
        total_loss = policy_loss + self.entropy_weight * entropy_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.controller.parameters(), 5.0)
        self.optimizer.step()
        
        return {
            'policy_loss': policy_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'total_loss': total_loss.item(),
            'reward_mean': rewards.mean().item(),
            'reward_std': rewards.std().item(),
            'baseline': self.baseline.item(),
            'advantage_mean': advantages.mean().item()
        }

def load_data(subset_percent=0.50):
    print(f"\n📂 Loading data ({subset_percent*100:.0f}% subset)...")
    sys.stdout.flush()
    
    with open(SPLIT_DIR / "train.json") as f:
        train_data = json.load(f)
    with open(SPLIT_DIR / "val.json") as f:
        val_data = json.load(f)
    
    train_paths_all = [item['path'] for item in train_data]
    train_labels_all = [item['class_idx'] for item in train_data]
    val_paths_all = [item['path'] for item in val_data]
    val_labels_all = [item['class_idx'] for item in val_data]
    
    num_classes = max(train_labels_all) + 1
    
    if subset_percent < 1.0:
        num_train = int(len(train_paths_all) * subset_percent)
        indices = random.sample(range(len(train_paths_all)), num_train)
        train_paths = [train_paths_all[i] for i in indices]
        train_labels = [train_labels_all[i] for i in indices]
    else:
        train_paths = train_paths_all
        train_labels = train_labels_all
    
    print(f"   ✓ Train samples: {len(train_paths)}")
    print(f"   ✓ Val samples: {len(val_paths_all)}")
    print(f"   ✓ Classes: {num_classes}")
    sys.stdout.flush()
    
    return train_paths, train_labels, val_paths_all, val_labels_all, num_classes

def evaluate_policy(policy, train_paths, train_labels, val_paths, val_labels, num_classes, epochs=20):
    base_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_transform = AugmentationTransform(policy, transforms.Compose([
        transforms.Resize((224, 224)),
    ]))
    
    final_train_transform = transforms.Compose([
        train_transform,
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_dataset = IndianPaintingsDataset(train_paths, train_labels, final_train_transform)
    val_dataset = IndianPaintingsDataset(val_paths, val_labels, base_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    
    model = ProxyCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    from sklearn.metrics import f1_score
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return f1

def main():
    train_paths, train_labels, val_paths, val_labels, num_classes = load_data(DATA_SUBSET_PERCENT)
    
    print("\n🤖 Initializing RL controller...")
    sys.stdout.flush()
    controller = PolicyController(num_ops=len(AUGMENTATION_OPS))
    trainer = REINFORCETrainer(controller, lr=LEARNING_RATE, entropy_weight=ENTROPY_WEIGHT)
    
    total_params = sum(p.numel() for p in controller.parameters())
    print(f"   ✓ Controller parameters: {total_params:,}")
    sys.stdout.flush()
    
    best_reward = 0.0
    best_policy = None
    search_history = []
    
    print(f"\n🔄 Starting RL search ({NUM_ITERATIONS} iterations)...")
    print("="*80)
    sys.stdout.flush()
    
    start_time = time.time()
    
    for iteration in range(1, NUM_ITERATIONS + 1):
        iter_start = time.time()
        
        print(f"\n📍 Iteration {iteration}/{NUM_ITERATIONS}")
        sys.stdout.flush()
        
        policies, log_probs, entropies = controller.forward(num_policies=POLICIES_PER_ITERATION)
        
        rewards = []
        for i, policy in enumerate(policies):
            policy_start = time.time()
            
            reward = evaluate_policy(
                policy, train_paths, train_labels, val_paths, val_labels, 
                num_classes, epochs=EPOCHS_PER_POLICY
            )
            rewards.append(reward)
            
            policy_time = time.time() - policy_start
            
            print(f"   Policy {i+1}/{POLICIES_PER_ITERATION}: F1={reward:.4f} (took {policy_time:.1f}s)")
            sys.stdout.flush()
            
            if reward > best_reward:
                best_reward = reward
                best_policy = policy
                print(f"   🌟 NEW BEST! F1={best_reward:.4f}")
                if best_reward > 0.5756:
                    print(f"   ✅✅✅ BEAT BASELINE! ✅✅✅")
                sys.stdout.flush()
        
        update_info = trainer.update(log_probs, rewards, entropies)
        
        iter_time = time.time() - iter_start
        elapsed = time.time() - start_time
        avg_time_per_iter = elapsed / iteration
        remaining_iters = NUM_ITERATIONS - iteration
        eta_seconds = avg_time_per_iter * remaining_iters
        eta_minutes = eta_seconds / 60
        
        print(f"\n   📊 Iteration Summary:")
        print(f"      • Best this iter: {max(rewards):.4f}")
        print(f"      • Avg this iter: {np.mean(rewards):.4f}")
        print(f"      • Best overall: {best_reward:.4f}")
        print(f"      • Baseline: 0.5756")
        if best_reward > 0.5756:
            improvement = ((best_reward - 0.5756) / 0.5756) * 100
            print(f"      • ✅ BEATING BASELINE by +{improvement:.1f}%!")
        else:
            gap = 0.5756 - best_reward
            print(f"      • Gap: -{gap:.4f}")
        print(f"      • Time: {iter_time/60:.1f} min")
        print(f"      • Elapsed: {elapsed/60:.1f} min")
        print(f"      • ETA: {eta_minutes:.1f} min")
        sys.stdout.flush()
        
        search_history.append({
            'iteration': iteration,
            'best_reward': max(rewards),
            'avg_reward': np.mean(rewards),
            'rewards': rewards,
            'update_info': update_info
        })
        
        if iteration % 5 == 0:
            with open(RESULTS_DIR / f"checkpoint_iter{iteration}.json", 'w') as f:
                json.dump({
                    'iteration': iteration,
                    'best_reward': best_reward,
                    'best_policy': best_policy,
                    'search_history': search_history
                }, f, indent=2)
            print(f"   💾 Checkpoint saved")
            sys.stdout.flush()
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("✅ RL SEARCH COMPLETED!")
    print("="*80)
    print(f"\n🏆 BEST POLICY FOUND:")
    print(f"   • F1 Score: {best_reward:.4f}")
    print(f"   • Baseline F1: 0.5756")
    if best_reward > 0.5756:
        improvement = ((best_reward - 0.5756) / 0.5756) * 100
        print(f"   • Improvement: +{improvement:.1f}%")
        print(f"   • ✅✅✅ BEAT BASELINE! ✅✅✅")
    else:
        gap = 0.5756 - best_reward
        print(f"   • Gap: -{gap:.4f}")
        print(f"   • Did not beat baseline")
    
    print(f"\n⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"   • Avg per iteration: {(total_time/NUM_ITERATIONS)/60:.1f} minutes")
    print(f"   • Total evaluations: {NUM_ITERATIONS * POLICIES_PER_ITERATION}")
    sys.stdout.flush()
    
    with open(RESULTS_DIR / "best_policy.json", 'w') as f:
        json.dump({
            'f1_score': best_reward,
            'policy': best_policy,
            'beat_baseline': best_reward > 0.5756
        }, f, indent=2)
    
    with open(RESULTS_DIR / "search_history.json", 'w') as f:
        json.dump(search_history, f, indent=2)
    
    print(f"\n💾 Results saved to: {RESULTS_DIR}/")
    print("="*80)
    sys.stdout.flush()

if __name__ == "__main__":
    main()
