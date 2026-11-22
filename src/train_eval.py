"""
Training and evaluation functions for child models.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def train_epoch(model, dataloader, criterion, optimizer, device, use_amp=True):
    """Train for one epoch.
    
    Args:
        model: Neural network model
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        use_amp: Whether to use automatic mixed precision
        
    Returns:
        Dictionary with training metrics
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == 'cuda' else None
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if use_amp and device.type == 'cuda':
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Statistics
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    
    return {
        'loss': epoch_loss,
        'accuracy': epoch_acc
    }


def evaluate(model, dataloader, criterion, device, compute_confusion=False, num_classes=14):
    """Evaluate model on validation/test set.
    
    Args:
        model: Neural network model
        dataloader: Data loader
        criterion: Loss function
        device: Device to evaluate on
        compute_confusion: Whether to compute confusion matrix
        num_classes: Number of classes
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Convert to numpy
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    total = len(all_labels)
    correct = (all_preds == all_labels).sum()
    
    accuracy = 100. * correct / total
    loss = running_loss / total
    
    # Macro metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    
    results = {
        'loss': loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }
    
    # Confusion matrix
    if compute_confusion:
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
        results['confusion_matrix'] = cm
        results['predictions'] = all_preds
        results['labels'] = all_labels
    
    return results


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                num_epochs, device, early_stopping_patience=None, use_amp=True,
                verbose=True):
    """Train model with validation.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        num_epochs: Number of epochs to train
        device: Device to train on
        early_stopping_patience: Stop if no improvement for N epochs (None to disable)
        use_amp: Use automatic mixed precision
        verbose: Print progress
        
    Returns:
        Dictionary with training history
    """
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'lr': []
    }
    
    best_val_f1 = 0.0
    best_model_state = None
    epochs_without_improvement = 0
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, use_amp)
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
        
        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        epoch_time = time.time() - epoch_start
        
        if verbose:
            print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s) - "
                  f"train_loss: {train_metrics['loss']:.4f}, "
                  f"train_acc: {train_metrics['accuracy']:.2f}%, "
                  f"val_loss: {val_metrics['loss']:.4f}, "
                  f"val_acc: {val_metrics['accuracy']:.2f}%, "
                  f"val_f1: {val_metrics['f1']:.4f}, "
                  f"lr: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Track best model
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_model_state = model.state_dict().copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        # Early stopping
        if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
            if verbose:
                print(f"Early stopping after {epoch+1} epochs (no improvement for {early_stopping_patience} epochs)")
            break
    
    total_time = time.time() - start_time
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    if verbose:
        print(f"\nTraining complete in {total_time:.1f}s")
        print(f"Best validation F1: {best_val_f1:.4f}")
    
    history['total_time'] = total_time
    history['best_val_f1'] = best_val_f1
    
    return history


def get_optimizer(model, optimizer_type='sgd', lr=0.01, momentum=0.9, 
                  weight_decay=5e-4, nesterov=True):
    """Create optimizer.
    
    Args:
        model: Model to optimize
        optimizer_type: 'sgd' or 'adam'
        lr: Learning rate
        momentum: Momentum (for SGD)
        weight_decay: Weight decay
        nesterov: Use Nesterov momentum (for SGD)
        
    Returns:
        Optimizer instance
    """
    if optimizer_type.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                        weight_decay=weight_decay, nesterov=nesterov)
    elif optimizer_type.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def get_scheduler(optimizer, scheduler_type='cosine', num_epochs=100, warmup_epochs=0):
    """Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer to schedule
        scheduler_type: 'cosine', 'step', or 'none'
        num_epochs: Total number of epochs
        warmup_epochs: Number of warmup epochs (linear warmup)
        
    Returns:
        Scheduler instance or None
    """
    if scheduler_type.lower() == 'cosine':
        if warmup_epochs > 0:
            # Cosine with warmup
            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    return epoch / warmup_epochs
                else:
                    progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
                    return 0.5 * (1 + np.cos(np.pi * progress))
            return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    elif scheduler_type.lower() == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    elif scheduler_type.lower() == 'none':
        return None
    
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


if __name__ == '__main__':
    print("=" * 80)
    print("TESTING TRAINING UTILITIES")
    print("=" * 80)
    
    from child_model import ProxyCNN
    from torch.utils.data import TensorDataset, DataLoader
    
    # Create dummy data
    print("\n[1/3] Creating dummy data...")
    X_train = torch.randn(100, 3, 96, 96)
    y_train = torch.randint(0, 14, (100,))
    X_val = torch.randn(30, 3, 96, 96)
    y_val = torch.randint(0, 14, (30,))
    
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val: {len(val_dataset)} samples")
    
    # Create model
    print("\n[2/3] Testing training...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    model = ProxyCNN(num_classes=14).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, 'sgd', lr=0.01)
    scheduler = get_scheduler(optimizer, 'cosine', num_epochs=5)
    
    # Train for a few epochs
    history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        num_epochs=5, device=device, use_amp=False, verbose=True
    )
    
    print(f"\n  Final train acc: {history['train_acc'][-1]:.2f}%")
    print(f"  Final val acc: {history['val_acc'][-1]:.2f}%")
    print(f"  Final val F1: {history['val_f1'][-1]:.4f}")
    
    # Test evaluation with confusion matrix
    print("\n[3/3] Testing evaluation with confusion matrix...")
    results = evaluate(model, val_loader, criterion, device, 
                      compute_confusion=True, num_classes=14)
    
    print(f"  Accuracy: {results['accuracy']:.2f}%")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall: {results['recall']:.4f}")
    print(f"  F1: {results['f1']:.4f}")
    print(f"  Confusion matrix shape: {results['confusion_matrix'].shape}")
    
    print("\n[OK] All training utilities tests passed!")
