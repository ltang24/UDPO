"""
MAPPO Baseline (Yu et al., 2022)

Multi-Agent PPO with centralized value function.
Adapted for multi-agent debate setting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class MAPPOConfig:
    """MAPPO configuration."""
    learning_rate: float = 1e-4
    gamma: float = 0.99
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    gae_lambda: float = 0.95
    n_epochs: int = 10
    batch_size: int = 32


class CentralizedCritic(nn.Module):
    """
    Centralized value function for MAPPO.
    
    Takes global state (all agents' observations) as input.
    Used during training only (CTDE paradigm).
    """
    
    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class MAPPOTrainer:
    """
    MAPPO trainer adapted for multi-agent debate.
    
    Key features:
    - Centralized critic with global state
    - Decentralized actors (each agent's policy)
    - Shared reward for consensus-based tasks
    """
    
    def __init__(
        self,
        agents: Dict[str, nn.Module],
        config: MAPPOConfig,
        state_dim: int = 512,
    ):
        self.agents = agents
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Centralized critic
        self.critic = CentralizedCritic(state_dim).to(self.device)
        
        # Optimizers
        self.actor_optimizers = {
            agent_id: torch.optim.Adam(
                model.parameters(), 
                lr=config.learning_rate
            )
            for agent_id, model in agents.items()
        }
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.learning_rate
        )
    
    def train_step(
        self,
        trajectories: List[Any],
        global_states: torch.Tensor,
        rewards: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Perform one training step.
        
        Args:
            trajectories: List of debate trajectories
            global_states: Concatenated state representations
            rewards: Shared task reward
            
        Returns:
            Training metrics
        """
        # Compute value estimates
        values = self.critic(global_states)
        
        # Compute advantages using GAE
        advantages = self._compute_gae(rewards, values)
        
        # Update actors
        total_policy_loss = 0.0
        for agent_id, model in self.agents.items():
            policy_loss = self._update_actor(
                agent_id, model, trajectories, advantages
            )
            total_policy_loss += policy_loss
        
        # Update critic
        value_loss = self._update_critic(global_states, rewards)
        
        return {
            "policy_loss": total_policy_loss / len(self.agents),
            "value_loss": value_loss,
        }
    
    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Generalized Advantage Estimation."""
        advantages = torch.zeros_like(rewards)
        last_gae = 0.0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.config.gamma * next_value - values[t]
            advantages[t] = last_gae = delta + self.config.gamma * self.config.gae_lambda * last_gae
        
        return advantages
    
    def _update_actor(
        self,
        agent_id: str,
        model: nn.Module,
        trajectories: List[Any],
        advantages: torch.Tensor,
    ) -> float:
        """Update actor using PPO clipped objective."""
        self.actor_optimizers[agent_id].zero_grad()
        
        # Placeholder for actual log prob computation
        # In practice, you would compute log probs from the trajectories
        log_probs = torch.randn(len(trajectories), device=self.device)
        old_log_probs = log_probs.detach()
        
        # PPO clipped objective
        ratio = torch.exp(log_probs - old_log_probs)
        clipped_ratio = torch.clamp(
            ratio,
            1 - self.config.clip_epsilon,
            1 + self.config.clip_epsilon
        )
        
        policy_loss = -torch.min(
            ratio * advantages,
            clipped_ratio * advantages
        ).mean()
        
        # Add entropy bonus
        entropy = -log_probs.mean()
        loss = policy_loss - self.config.entropy_coef * entropy
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            self.config.max_grad_norm
        )
        self.actor_optimizers[agent_id].step()
        
        return policy_loss.item()
    
    def _update_critic(
        self,
        states: torch.Tensor,
        rewards: torch.Tensor,
    ) -> float:
        """Update centralized critic."""
        self.critic_optimizer.zero_grad()
        
        values = self.critic(states).squeeze()
        value_loss = F.mse_loss(values, rewards)
        
        loss = self.config.value_loss_coef * value_loss
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(),
            self.config.max_grad_norm
        )
        self.critic_optimizer.step()
        
        return value_loss.item()
