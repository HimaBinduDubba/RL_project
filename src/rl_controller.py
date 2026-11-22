"""
Stage 5: RL Controller for augmentation policy search.

LSTM-based controller that generates augmentation policies and learns
via REINFORCE (policy gradient) to maximize validation F1 score.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict


class LSTMController(nn.Module):
    """LSTM controller that generates augmentation policies.
    
    The controller outputs a sequence of (operation, probability, magnitude)
    tuples that form an augmentation policy. It learns to generate policies
    that maximize validation performance via REINFORCE.
    
    Architecture:
        - Embedding layer for operation indices
        - 2-layer LSTM with hidden size 128
        - Three output heads: operation, probability, magnitude
    """
    
    def __init__(
        self,
        num_operations: int,
        num_sub_policies: int = 5,
        ops_per_sub_policy: int = 2,
        hidden_size: int = 128,
        num_layers: int = 2,
        temperature: float = 1.0
    ):
        """Initialize the LSTM controller.
        
        Args:
            num_operations: Number of available augmentation operations
            num_sub_policies: Number of sub-policies in a policy
            ops_per_sub_policy: Number of operations per sub-policy
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            temperature: Softmax temperature for sampling
        """
        super().__init__()
        
        self.num_operations = num_operations
        self.num_sub_policies = num_sub_policies
        self.ops_per_sub_policy = ops_per_sub_policy
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.temperature = temperature
        
        # Total steps = sub_policies * ops_per_sub_policy * 3 (op, prob, mag)
        self.num_steps = num_sub_policies * ops_per_sub_policy * 3
        
        # Embedding for operation indices (used as input after first step)
        # Need to embed: operations (num_operations) + probabilities (11) + magnitudes (10)
        total_vocab_size = num_operations + 11 + 10
        self.embedding = nn.Embedding(total_vocab_size, hidden_size)
        
        # LSTM core
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Output heads
        self.op_head = nn.Linear(hidden_size, num_operations)  # Operation selection
        self.prob_head = nn.Linear(hidden_size, 11)  # Probability (0.0 to 1.0 in steps of 0.1)
        self.mag_head = nn.Linear(hidden_size, 10)  # Magnitude (0 to 9)
        
        # Learnable start token
        self.start_token = nn.Parameter(torch.randn(1, 1, hidden_size))
        
    def forward(
        self,
        batch_size: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Generate a batch of augmentation policies.
        
        Args:
            batch_size: Number of policies to generate
            
        Returns:
            operations: [batch, num_sub_policies, ops_per_sub_policy]
            probabilities: [batch, num_sub_policies, ops_per_sub_policy]
            magnitudes: [batch, num_sub_policies, ops_per_sub_policy]
            log_probs: Dictionary with log probabilities for each decision
        """
        device = next(self.parameters()).device
        
        # Initialize LSTM hidden state
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        
        # Start token
        input_token = self.start_token.expand(batch_size, 1, -1)
        
        # Storage for generated policy and log probabilities
        operations = []
        probabilities = []
        magnitudes = []
        
        log_probs_op = []
        log_probs_prob = []
        log_probs_mag = []
        
        # Generate policy step by step
        for step in range(self.num_steps):
            # LSTM step
            lstm_out, (h, c) = self.lstm(input_token, (h, c))
            lstm_out = lstm_out.squeeze(1)  # [batch, hidden_size]
            
            # Determine what to generate at this step
            step_type = step % 3  # 0: operation, 1: probability, 2: magnitude
            
            if step_type == 0:
                # Generate operation
                op_logits = self.op_head(lstm_out) / self.temperature
                op_dist = torch.distributions.Categorical(logits=op_logits)
                op = op_dist.sample()
                operations.append(op)
                log_probs_op.append(op_dist.log_prob(op))
                
                # Use operation as next input
                input_token = self.embedding(op).unsqueeze(1)
                
            elif step_type == 1:
                # Generate probability
                prob_logits = self.prob_head(lstm_out) / self.temperature
                prob_dist = torch.distributions.Categorical(logits=prob_logits)
                prob_idx = prob_dist.sample()
                probabilities.append(prob_idx)
                log_probs_prob.append(prob_dist.log_prob(prob_idx))
                
                # Use probability index as next input (offset by num_operations)
                input_token = self.embedding(prob_idx + self.num_operations).unsqueeze(1)
                
            else:  # step_type == 2
                # Generate magnitude
                mag_logits = self.mag_head(lstm_out) / self.temperature
                mag_dist = torch.distributions.Categorical(logits=mag_logits)
                mag = mag_dist.sample()
                magnitudes.append(mag)
                log_probs_mag.append(mag_dist.log_prob(mag))
                
                # Use magnitude as next input (offset further)
                input_token = self.embedding(mag + self.num_operations + 11).unsqueeze(1)
        
        # Reshape to [batch, num_sub_policies, ops_per_sub_policy]
        operations = torch.stack(operations, dim=1).view(
            batch_size, self.num_sub_policies, self.ops_per_sub_policy
        )
        probabilities = torch.stack(probabilities, dim=1).view(
            batch_size, self.num_sub_policies, self.ops_per_sub_policy
        )
        magnitudes = torch.stack(magnitudes, dim=1).view(
            batch_size, self.num_sub_policies, self.ops_per_sub_policy
        )
        
        # Combine log probabilities
        log_probs = {
            'operations': torch.stack(log_probs_op, dim=1),
            'probabilities': torch.stack(log_probs_prob, dim=1),
            'magnitudes': torch.stack(log_probs_mag, dim=1)
        }
        
        return operations, probabilities, magnitudes, log_probs
    
    def decode_policy(
        self,
        operations: torch.Tensor,
        probabilities: torch.Tensor,
        magnitudes: torch.Tensor,
        op_names: List[str]
    ) -> List[List[Tuple[str, float, int]]]:
        """Decode policy tensors to human-readable format.
        
        Args:
            operations: [batch, num_sub_policies, ops_per_sub_policy]
            probabilities: [batch, num_sub_policies, ops_per_sub_policy]
            magnitudes: [batch, num_sub_policies, ops_per_sub_policy]
            op_names: List of operation names
            
        Returns:
            List of policies, each policy is a list of sub-policies,
            each sub-policy is a list of (op_name, prob, mag) tuples
        """
        batch_size = operations.size(0)
        policies = []
        
        for b in range(batch_size):
            policy = []
            for i in range(self.num_sub_policies):
                sub_policy = []
                for j in range(self.ops_per_sub_policy):
                    op_idx = operations[b, i, j].item()
                    prob_idx = probabilities[b, i, j].item()
                    mag = magnitudes[b, i, j].item()
                    
                    op_name = op_names[op_idx]
                    prob = prob_idx / 10.0  # Convert to 0.0-1.0
                    
                    sub_policy.append((op_name, prob, mag))
                
                policy.append(sub_policy)
            
            policies.append(policy)
        
        return policies


class REINFORCETrainer:
    """REINFORCE trainer for the LSTM controller.
    
    Uses policy gradient to train the controller to generate policies
    that maximize validation F1 score.
    """
    
    def __init__(
        self,
        controller: LSTMController,
        baseline_decay: float = 0.95,
        entropy_weight: float = 0.0001,
        lr: float = 0.00035,
        clip_grad_norm: float = 5.0
    ):
        """Initialize the REINFORCE trainer.
        
        Args:
            controller: LSTM controller to train
            baseline_decay: Exponential moving average decay for baseline
            entropy_weight: Weight for entropy regularization
            lr: Learning rate
            clip_grad_norm: Gradient clipping threshold
        """
        self.controller = controller
        self.baseline_decay = baseline_decay
        self.entropy_weight = entropy_weight
        self.clip_grad_norm = clip_grad_norm
        
        # Optimizer
        self.optimizer = torch.optim.Adam(controller.parameters(), lr=lr)
        
        # Baseline (exponential moving average of rewards)
        self.baseline = None
        
        # History
        self.history = {
            'rewards': [],
            'baselines': [],
            'advantages': [],
            'policy_losses': [],
            'entropy_losses': [],
            'total_losses': []
        }
    
    def compute_loss(
        self,
        log_probs: Dict[str, torch.Tensor],
        rewards: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute REINFORCE loss.
        
        Args:
            log_probs: Dictionary with log probabilities for each decision
            rewards: [batch] Validation F1 scores
            
        Returns:
            policy_loss: Policy gradient loss
            entropy_loss: Entropy regularization loss
            total_loss: Combined loss
        """
        # Compute baseline (exponential moving average)
        if self.baseline is None:
            self.baseline = rewards.mean().item()
        else:
            self.baseline = (
                self.baseline_decay * self.baseline +
                (1 - self.baseline_decay) * rewards.mean().item()
            )
        
        # Compute advantages
        advantages = rewards - self.baseline
        
        # Sum log probabilities for each policy
        log_prob_sum = (
            log_probs['operations'].sum(dim=1) +
            log_probs['probabilities'].sum(dim=1) +
            log_probs['magnitudes'].sum(dim=1)
        )
        
        # Policy gradient loss
        policy_loss = -(log_prob_sum * advantages).mean()
        
        # Entropy regularization (encourage exploration)
        # Compute entropy from log probs (higher magnitude = less entropy)
        entropy = -(log_prob_sum.mean())
        entropy_loss = -self.entropy_weight * entropy
        
        # Total loss
        total_loss = policy_loss + entropy_loss
        
        return policy_loss, entropy_loss, total_loss
    
    def update(
        self,
        log_probs: Dict[str, torch.Tensor],
        rewards: torch.Tensor
    ) -> Dict[str, float]:
        """Perform one update step.
        
        Args:
            log_probs: Dictionary with log probabilities for each decision
            rewards: [batch] Validation F1 scores
            
        Returns:
            Dictionary with loss values
        """
        # Compute loss
        policy_loss, entropy_loss, total_loss = self.compute_loss(log_probs, rewards)
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.controller.parameters(),
            self.clip_grad_norm
        )
        
        # Update
        self.optimizer.step()
        
        # Store history
        advantages = rewards - self.baseline
        self.history['rewards'].append(rewards.mean().item())
        self.history['baselines'].append(self.baseline)
        self.history['advantages'].append(advantages.mean().item())
        self.history['policy_losses'].append(policy_loss.item())
        self.history['entropy_losses'].append(entropy_loss.item())
        self.history['total_losses'].append(total_loss.item())
        
        return {
            'policy_loss': policy_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'total_loss': total_loss.item(),
            'reward_mean': rewards.mean().item(),
            'reward_std': rewards.std().item(),
            'baseline': self.baseline,
            'advantage_mean': advantages.mean().item()
        }
    
    def save_checkpoint(self, path: str):
        """Save trainer checkpoint."""
        checkpoint = {
            'controller_state_dict': self.controller.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'baseline': self.baseline,
            'history': self.history
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """Load trainer checkpoint."""
        checkpoint = torch.load(path, map_location='cpu')
        self.controller.load_state_dict(checkpoint['controller_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.baseline = checkpoint['baseline']
        self.history = checkpoint['history']
