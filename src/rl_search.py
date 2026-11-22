"""
Stage 5: RL search loop for augmentation policy discovery.

Coordinates the RL search: generates policies, evaluates them,
computes rewards, and updates the controller.
"""

import torch
import time
import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np

from rl_controller import LSTMController, REINFORCETrainer
from augmentations import Policy, apply_policy_to_dataset
from child_model import ProxyCNN
from train_eval import train_model, evaluate, get_optimizer, get_scheduler
from datasets import IndianPaintingsDataset


class PolicyEvaluator:
    """Evaluates augmentation policies by training a child model."""
    
    def __init__(
        self,
        train_dataset: IndianPaintingsDataset,
        val_dataset: IndianPaintingsDataset,
        num_classes: int,
        device: torch.device,
        num_epochs: int = 15,
        batch_size: int = 64,
        lr: float = 0.01,
        use_amp: bool = False
    ):
        """Initialize the policy evaluator.
        
        Args:
            train_dataset: Training dataset (without augmentation transforms)
            val_dataset: Validation dataset
            num_classes: Number of classes
            device: Device to train on
            num_epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
            use_amp: Use automatic mixed precision
        """
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.num_classes = num_classes
        self.device = device
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.use_amp = use_amp
    
    def evaluate_policy(
        self,
        policy: Policy,
        verbose: bool = False
    ) -> Dict[str, float]:
        """Evaluate a single policy.
        
        Args:
            policy: Augmentation policy to evaluate
            verbose: Print training progress
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Apply policy to dataset
        augmented_train = apply_policy_to_dataset(
            self.train_dataset,
            policy,
            apply_base_transforms=True
        )
        
        # Create dataloaders
        train_loader = torch.utils.data.DataLoader(
            augmented_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == 'cuda')
        )
        
        val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == 'cuda')
        )
        
        # Create fresh model
        model = ProxyCNN(num_classes=self.num_classes).to(self.device)
        
        # Setup training
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = get_optimizer(
            model,
            optimizer_type='sgd',
            lr=self.lr,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True
        )
        scheduler = get_scheduler(
            optimizer,
            scheduler_type='cosine',
            num_epochs=self.num_epochs
        )
        
        # Train
        history = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            num_epochs=self.num_epochs,
            device=self.device,
            use_amp=self.use_amp,
            verbose=verbose
        )
        
        # Evaluate
        results = evaluate(
            model, val_loader, criterion, self.device,
            compute_confusion=False, num_classes=self.num_classes
        )
        
        return {
            'val_f1': results['f1'],
            'val_acc': results['accuracy'],
            'best_val_f1': history['best_val_f1'],
            'train_acc': history['train_acc'][-1]
        }
    
    def evaluate_policies(
        self,
        policies: List[Policy],
        verbose: bool = False
    ) -> List[Dict[str, float]]:
        """Evaluate multiple policies.
        
        Args:
            policies: List of policies to evaluate
            verbose: Print training progress
            
        Returns:
            List of evaluation results
        """
        results = []
        for i, policy in enumerate(policies):
            if verbose:
                print(f"Evaluating policy {i+1}/{len(policies)}...", flush=True)
            result = self.evaluate_policy(policy, verbose=False)
            results.append(result)
            if verbose:
                print(f"  val_f1={result['val_f1']:.4f}", flush=True)
        
        return results


class RLSearchLoop:
    """Main RL search loop."""
    
    def __init__(
        self,
        controller: LSTMController,
        trainer: REINFORCETrainer,
        evaluator: PolicyEvaluator,
        op_names: List[str],
        save_dir: Path
    ):
        """Initialize the RL search loop.
        
        Args:
            controller: LSTM controller
            trainer: REINFORCE trainer
            evaluator: Policy evaluator
            op_names: List of operation names
            save_dir: Directory to save results
        """
        self.controller = controller
        self.trainer = trainer
        self.evaluator = evaluator
        self.op_names = op_names
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Search history
        self.history = {
            'iterations': [],
            'policies': [],
            'rewards': [],
            'training_metrics': []
        }
        
        self.best_policy = None
        self.best_reward = -float('inf')
    
    def run_iteration(
        self,
        iteration: int,
        num_policies: int = 8,
        verbose: bool = True
    ) -> Dict[str, float]:
        """Run one iteration of the search loop.
        
        Args:
            iteration: Iteration number
            num_policies: Number of policies to sample and evaluate
            verbose: Print progress
            
        Returns:
            Dictionary with iteration metrics
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"RL SEARCH ITERATION {iteration}")
            print(f"{'='*70}\n")
        
        start_time = time.time()
        
        # 1. Sample policies from controller
        if verbose:
            print(f"Sampling {num_policies} policies from controller...")
        
        self.controller.eval()
        with torch.no_grad():
            operations, probabilities, magnitudes, _ = self.controller(
                batch_size=num_policies
            )
        
        # Decode to Policy objects
        decoded_policies = self.controller.decode_policy(
            operations, probabilities, magnitudes, self.op_names
        )
        
        policies = []
        for decoded_policy in decoded_policies:
            # Convert to Policy object
            policy = Policy(sub_policies=decoded_policy)
            policies.append(policy)
        
        # 2. Evaluate policies
        if verbose:
            print(f"Evaluating {num_policies} policies...")
        
        eval_start = time.time()
        eval_results = self.evaluator.evaluate_policies(policies, verbose=verbose)
        eval_time = time.time() - eval_start
        
        # Extract rewards (validation F1 scores)
        rewards = torch.tensor(
            [r['val_f1'] for r in eval_results],
            dtype=torch.float32,
            device=next(self.controller.parameters()).device
        )
        
        # 3. Update controller
        if verbose:
            print(f"\nUpdating controller...")
        
        self.controller.train()
        
        # Re-generate policies to get log probs
        operations, probabilities, magnitudes, log_probs = self.controller(
            batch_size=num_policies
        )
        
        # Update
        update_metrics = self.trainer.update(log_probs, rewards)
        
        # 4. Track best policy
        best_idx = rewards.argmax().item()
        if rewards[best_idx] > self.best_reward:
            self.best_reward = rewards[best_idx].item()
            self.best_policy = policies[best_idx]
            
            if verbose:
                print(f"\n[NEW BEST POLICY] F1={self.best_reward:.4f}")
                print(self.best_policy)
        
        # 5. Save results
        iteration_time = time.time() - start_time
        
        iteration_data = {
            'iteration': iteration,
            'num_policies': num_policies,
            'time': iteration_time,
            'eval_time': eval_time,
            'reward_mean': rewards.mean().item(),
            'reward_std': rewards.std().item(),
            'reward_min': rewards.min().item(),
            'reward_max': rewards.max().item(),
            'best_reward_so_far': self.best_reward,
            **update_metrics
        }
        
        self.history['iterations'].append(iteration)
        self.history['rewards'].append(rewards.cpu().numpy().tolist())
        self.history['training_metrics'].append(iteration_data)
        
        # Save policies as strings
        policy_strs = [str(p) for p in policies]
        self.history['policies'].append(policy_strs)
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Iteration {iteration} complete:")
            print(f"  Time: {iteration_time:.1f}s (eval: {eval_time:.1f}s)")
            print(f"  Reward: {rewards.mean():.4f} +/- {rewards.std():.4f}")
            print(f"  Range: [{rewards.min():.4f}, {rewards.max():.4f}]")
            print(f"  Best so far: {self.best_reward:.4f}")
            print(f"  Policy loss: {update_metrics['policy_loss']:.4f}")
            print(f"  Baseline: {update_metrics['baseline']:.4f}")
            print(f"{'='*70}\n")
        
        return iteration_data
    
    def run(
        self,
        num_iterations: int,
        policies_per_iteration: int = 8,
        save_every: int = 5,
        verbose: bool = True
    ):
        """Run the full RL search.
        
        Args:
            num_iterations: Number of search iterations
            policies_per_iteration: Number of policies per iteration
            save_every: Save checkpoint every N iterations
            verbose: Print progress
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"STARTING RL SEARCH")
            print(f"{'='*70}")
            print(f"Iterations: {num_iterations}")
            print(f"Policies per iteration: {policies_per_iteration}")
            print(f"Total policy evaluations: {num_iterations * policies_per_iteration}")
            print(f"{'='*70}\n")
        
        for iteration in range(1, num_iterations + 1):
            # Run iteration
            self.run_iteration(
                iteration,
                num_policies=policies_per_iteration,
                verbose=verbose
            )
            
            # Save checkpoint
            if iteration % save_every == 0:
                self.save_checkpoint(f"checkpoint_iter{iteration}.pt")
                self.save_history(f"history_iter{iteration}.json")
        
        # Save final results
        self.save_checkpoint("checkpoint_final.pt")
        self.save_history("history_final.json")
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"RL SEARCH COMPLETE")
            print(f"{'='*70}")
            print(f"Total iterations: {num_iterations}")
            print(f"Best policy F1: {self.best_reward:.4f}")
            print(f"\nBest policy:")
            print(self.best_policy)
            print(f"{'='*70}\n")
    
    def save_checkpoint(self, filename: str):
        """Save search checkpoint."""
        self.trainer.save_checkpoint(self.save_dir / filename)
    
    def save_history(self, filename: str):
        """Save search history."""
        with open(self.save_dir / filename, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, filename: str):
        """Load search checkpoint."""
        self.trainer.load_checkpoint(self.save_dir / filename)
