"""
Stage 5: Proper RL-Driven Augmentation Policy Search
This version is optimized to actually beat baseline results.

Configuration:
- 50 iterations (enough for learning)
- 10 policies per iteration (good exploration)
- 30% data subset (420 images - good representation)
- 20 epochs per policy (enough training)
- Estimated time: 18-24 hours on CPU

Goal: Beat baseline F1 of 0.5756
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
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from PIL import Image
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple
import torch.nn.functional as F

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Paths
SPLIT_DIR = Path("data/splits")
RESULTS_DIR = Path("results/rl_search_proper")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# RL Configuration - Optimized for beating baseline
NUM_ITERATIONS = 50  # More iterations for better learning
POLICIES_PER_ITERATION = 10  # More policies per iteration
EPOCHS_PER_POLICY = 20  # More epochs per evaluation
DATA_SUBSET_PERCENT = 0.30  # 30% of data (420 images)
LEARNING_RATE = 0.00035
ENTROPY_WEIGHT = 0.01

# Augmentation operations (17 total)
AUGMENTATION_OPS = [
    'AutoContrast', 'Brightness', 'Color', 'Contrast', 'Cutout',
    'Equalize', 'HorizontalFlip', 'Invert', 'Posterize', 'Rotate',
    'Sharpness', 'ShearX', 'ShearY', 'Solarize', 'TranslateX',
    'TranslateY', 'VerticalFlip'
]

NUM_SUB_POLICIES = 5  # Each policy has 5 sub-policies
OPS_PER_SUB_POLICY = 2  # Each sub-policy has 2 operations

print("="*80, flush=True)
print("RL-DRIVEN AUGMENTATION POLICY SEARCH - PROPER VERSION", flush=True)
print("="*80, flush=True)
print(f"\n🎯 Goal: Beat baseline F1 of 0.5756", flush=True)
print(f"\n⚙️  Configuration:", flush=True)
print(f"   • Iterations: {NUM_ITERATIONS}", flush=True)
print(f"   • Policies per iteration: {POLICIES_PER_ITERATION}", flush=True)
print(f"   • Epochs per policy: {EPOCHS_PER_POLICY}", flush=True)
print(f"   • Data subset: {DATA_SUBSET_PERCENT*100:.0f}%", flush=True)
print(f"   • Learning rate: {LEARNING_RATE}", flush=True)
print(f"   • Total evaluations: {NUM_ITERATIONS * POLICIES_PER_ITERATION}", flush=True)
print(f"\n⏱️  Estimated time: 18-24 hours", flush=True)
print(f"\n🚀 Starting at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
print("="*80, flush=True)

class IndianPaintingsDataset(Dataset):
    """Dataset for Indian Paintings"""
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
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
    """Lightweight proxy model for fast policy evaluation"""
    
    def __init__(self, num_classes=14):
        super(ProxyCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 4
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
    """Apply augmentation policy to images"""
    
    def __init__(self, policy: List[Tuple], base_transform):
        self.policy = policy
        self.base_transform = base_transform
        
    def __call__(self, img):
        # Apply base transform first
        img = self.base_transform(img)
        
        # Apply each sub-policy
        for sub_policy in self.policy:
            for op_name, prob, magnitude in sub_policy:
                if random.random() < prob:
                    img = self.apply_op(img, op_name, magnitude)
        
        return img
    
    def apply_op(self, img, op_name, magnitude):
        """Apply a single augmentation operation"""
        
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
    """LSTM-based controller for generating augmentation policies"""
    
    def __init__(self, num_ops=17, hidden_size=100):
        super(PolicyController, self).__init__()
        
        self.num_ops = num_ops
        self.hidden_size = hidden_size
        
        # LSTM for sequential decision making
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        
        # Output heads for each decision
        self.op_head = nn.Linear(hidden_size, num_ops)  # Which operation
        self.prob_head = nn.Linear(hidden_size, 10)     # Probability (discretized)
        self.mag_head = nn.Linear(hidden_size, 10)      # Magnitude (discretized)
        
    def forward(self, num_policies=1):
        """Generate augmentation policies"""
        
        policies = []
        log_probs_all = []
        entropies_all = []
        
        for _ in range(num_policies):
            policy = []
            log_probs = []
            entropies = []
            
            # Initialize LSTM hidden state
            h = torch.zeros(1, 1, self.hidden_size)
            c = torch.zeros(1, 1, self.hidden_size)
            
            # Generate 5 sub-policies
            for _ in range(NUM_SUB_POLICIES):
                sub_policy = []
                
                # Generate 2 operations per sub-policy
                for _ in range(OPS_PER_SUB_POLICY):
                    # LSTM step
                    dummy_input = torch.zeros(1, 1, 1)
                    lstm_out, (h, c) = self.lstm(dummy_input, (h, c))
                    lstm_out = lstm_out.squeeze(0)
                    
                    # Sample operation
                    op_logits = self.op_head(lstm_out)
                    op_probs = F.softmax(op_logits, dim=-1)
                    op_dist = torch.distributions.Categorical(op_probs)
                    op_idx = op_dist.sample()
                    log_probs.append(op_dist.log_prob(op_idx))
                    entropies.append(op_dist.entropy())
                    
                    # Sample probability
                    prob_logits = self.prob_head(lstm_out)
                    prob_probs = F.softmax(prob_logits, dim=-1)
                    prob_dist = torch.distributions.Categorical(prob_probs)
                    prob_idx = prob_dist.sample()
                    log_probs.append(prob_dist.log_prob(prob_idx))
                    entropies.append(prob_dist.entropy())
                    
                    # Sample magnitude
                    mag_logits = self.mag_head(lstm_out)
                    mag_probs = F.softmax(mag_logits, dim=-1)
                    mag_dist = torch.distributions.Categorical(mag_probs)
                    mag_idx = mag_dist.sample()
                    log_probs.append(mag_dist.log_prob(mag_idx))
                    entropies.append(mag_dist.entropy())
                    
                    # Convert to actual values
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
    """REINFORCE algorithm trainer"""
    
    def __init__(self, controller, lr=0.00035, entropy_weight=0.01):
        self.controller = controller
        self.optimizer = optim.Adam(controller.parameters(), lr=lr)
        self.entropy_weight = entropy_weight
        self.baseline = None
        
    def update(self, log_probs, rewards, entropies):
        """Update controller using REINFORCE"""
        
        # Convert rewards to tensor
        rewards = torch.FloatTensor(rewards)
        
        # Update baseline (moving average)
        if self.baseline is None:
            self.baseline = rewards.mean()
        else:
            self.baseline = 0.9 * self.baseline + 0.1 * rewards.mean()
        
        # Compute advantages
        advantages = rewards - self.baseline
        
        # Normalize advantages
        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Compute loss
        policy_loss = -(log_probs * advantages).mean()
        entropy_loss = -entropies.mean()
        total_loss = policy_loss + self.entropy_weight * entropy_loss
        
        # Update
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

def load_data(subset_percent=0.30):
    """Load training and validation data with subset sampling"""
    
    print(f"\n📂 Loading data ({subset_percent*100:.0f}% subset)...", flush=True)
    
    # Load splits
    with open(SPLIT_DIR / "train.json") as f:
        train_data = json.load(f)
    with open(SPLIT_DIR / "val.json") as f:
        val_data = json.load(f)
    
    # Extract paths and labels from new format
    train_paths_all = [item['path'] for item in train_data]
    train_labels_all = [item['class_idx'] for item in train_data]
    val_paths_all = [item['path'] for item in val_data]
    val_labels_all = [item['class_idx'] for item in val_data]
    
    # Get number of classes
    num_classes = max(train_labels_all) + 1
    
    # Create subset if needed
    if subset_percent < 1.0:
        num_train = int(len(train_paths_all) * subset_percent)
        indices = random.sample(range(len(train_paths_all)), num_train)
        train_paths = [train_paths_all[i] for i in indices]
        train_labels = [train_labels_all[i] for i in indices]
    else:
        train_paths = train_paths_all
        train_labels = train_labels_all
    
    print(f"   ✓ Train samples: {len(train_paths)}", flush=True)
    print(f"   ✓ Val samples: {len(val_paths_all)}", flush=True)
    print(f"   ✓ Classes: {num_classes}", flush=True)
    
    return train_paths, train_labels, val_paths_all, val_labels_all, num_classes

def evaluate_policy(policy, train_paths, train_labels, val_paths, val_labels, num_classes, epochs=20):
    """Evaluate an augmentation policy"""
    
    # Base transform
    base_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Training transform with policy
    train_transform = AugmentationTransform(policy, transforms.Compose([
        transforms.Resize((224, 224)),
    ]))
    
    # Add tensor conversion after augmentation
    final_train_transform = transforms.Compose([
        train_transform,
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = IndianPaintingsDataset(train_paths, train_labels, final_train_transform)
    val_dataset = IndianPaintingsDataset(val_paths, val_labels, base_transform)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Create model
    model = ProxyCNN(num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Train
    model.train()
    for epoch in range(epochs):
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    # Evaluate
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Compute F1 score
    from sklearn.metrics import f1_score
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return f1

def main():
    """Main RL search loop"""
    
    # Load data
    train_paths, train_labels, val_paths, val_labels, num_classes = load_data(DATA_SUBSET_PERCENT)
    
    # Initialize controller and trainer
    print("\n🤖 Initializing RL controller...", flush=True)
    controller = PolicyController(num_ops=len(AUGMENTATION_OPS))
    trainer = REINFORCETrainer(controller, lr=LEARNING_RATE, entropy_weight=ENTROPY_WEIGHT)
    
    total_params = sum(p.numel() for p in controller.parameters())
    print(f"   ✓ Controller parameters: {total_params:,}", flush=True)
    
    # Track best policy
    best_reward = 0.0
    best_policy = None
    search_history = []
    
    # Main RL loop
    print(f"\n🔄 Starting RL search ({NUM_ITERATIONS} iterations)...", flush=True)
    print("="*80, flush=True)
    
    start_time = time.time()
    
    for iteration in range(1, NUM_ITERATIONS + 1):
        iter_start = time.time()
        
        print(f"\n📍 Iteration {iteration}/{NUM_ITERATIONS}", flush=True)
        
        # Generate and evaluate policies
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
            
            # Write progress to file immediately
            progress_file = RESULTS_DIR / "progress.txt"
            with open(progress_file, 'a') as f:
                f.write(f"Iter {iteration}/{NUM_ITERATIONS} - Policy {i+1}/{POLICIES_PER_ITERATION}: F1={reward:.4f} ({policy_time:.1f}s)\n")
            
            print(f"   Policy {i+1}/{POLICIES_PER_ITERATION}: F1={reward:.4f} ({policy_time:.1f}s)", flush=True)
            
            # Track best
            if reward > best_reward:
                best_reward = reward
                best_policy = policy
                with open(progress_file, 'a') as f:
                    f.write(f"   🌟 NEW BEST! F1={best_reward:.4f}\n")
                print(f"   🌟 NEW BEST! F1={best_reward:.4f}", flush=True)
        
        # Update controller
        update_info = trainer.update(log_probs, rewards, entropies)
        
        # Log iteration results
        iter_time = time.time() - iter_start
        elapsed = time.time() - start_time
        avg_time_per_iter = elapsed / iteration
        remaining_iters = NUM_ITERATIONS - iteration
        eta_seconds = avg_time_per_iter * remaining_iters
        eta_hours = eta_seconds / 3600
        
        print(f"\n   📊 Iteration Summary:", flush=True)
        print(f"      • Best reward this iter: {max(rewards):.4f}", flush=True)
        print(f"      • Avg reward this iter: {np.mean(rewards):.4f}", flush=True)
        print(f"      • Best overall: {best_reward:.4f}", flush=True)
        print(f"      • Time: {iter_time:.1f}s", flush=True)
        print(f"      • Total elapsed: {elapsed/3600:.1f}h", flush=True)
        print(f"      • ETA: {eta_hours:.1f}h", flush=True)
        print(f"      • Policy loss: {update_info['policy_loss']:.4f}", flush=True)
        
        # Save history
        search_history.append({
            'iteration': iteration,
            'best_reward': max(rewards),
            'avg_reward': np.mean(rewards),
            'rewards': rewards,
            'update_info': update_info
        })
        
        # Save checkpoint every 5 iterations
        if iteration % 5 == 0:
            with open(RESULTS_DIR / f"checkpoint_iter{iteration}.json", 'w') as f:
                json.dump({
                    'iteration': iteration,
                    'best_reward': best_reward,
                    'best_policy': best_policy,
                    'search_history': search_history
                }, f, indent=2)
            print(f"   💾 Checkpoint saved", flush=True)
    
    # Final results
    total_time = time.time() - start_time
    
    print("\n" + "="*80, flush=True)
    print("✅ RL SEARCH COMPLETED!", flush=True)
    print("="*80, flush=True)
    print(f"\n🏆 BEST POLICY FOUND:", flush=True)
    print(f"   • F1 Score: {best_reward:.4f}", flush=True)
    print(f"   • Baseline F1: 0.5756", flush=True)
    if best_reward > 0.5756:
        improvement = ((best_reward - 0.5756) / 0.5756) * 100
        print(f"   • Improvement: +{improvement:.1f}%", flush=True)
        print(f"   • ✅ BEAT BASELINE!", flush=True)
    else:
        gap = 0.5756 - best_reward
        print(f"   • Gap to baseline: -{gap:.4f}", flush=True)
        print(f"   • ❌ Did not beat baseline", flush=True)
    
    print(f"\n⏱️  Total time: {total_time/3600:.2f} hours ({total_time/60:.1f} minutes)", flush=True)
    print(f"   • Avg per iteration: {(total_time/NUM_ITERATIONS)/60:.1f} minutes", flush=True)
    print(f"   • Total evaluations: {NUM_ITERATIONS * POLICIES_PER_ITERATION}", flush=True)
    
    # Save final results
    with open(RESULTS_DIR / "best_policy.json", 'w') as f:
        json.dump({
            'f1_score': best_reward,
            'policy': best_policy,
            'beat_baseline': best_reward > 0.5756
        }, f, indent=2)
    
    with open(RESULTS_DIR / "search_history.json", 'w') as f:
        json.dump(search_history, f, indent=2)
    
    print(f"\n💾 Results saved to: {RESULTS_DIR}/", flush=True)
    print("="*80, flush=True)

if __name__ == "__main__":
    main()
