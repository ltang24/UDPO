"""
RMAAC Baseline (He et al., 2023)

Robust Multi-Agent Actor-Critic with state uncertainty modeling.
Adapted for multi-agent debate setting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class RMAACConfig:
    """RMAAC configuration."""
    learning_rate: float = 1e-4
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2  # Temperature for SAC-style entropy
    adversarial_epsilon: float = 0.1  # Perturbation budget
    n_adversarial_steps: int = 5
    batch_size: int = 32


class RobustActor(nn.Module):
    """
    Actor network with adversarial training for robustness.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, state: torch.Tensor):
        features = self.network(state)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(-20, 2)
        return mean, log_std
    
    def sample(self, state: torch.Tensor):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob


class RobustCritic(nn.Module):
    """
    Critic network that models state uncertainty.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat([state, action], dim=-1))


class RMAACTrainer:
    """
    RMAAC trainer adapted for multi-agent debate.
    
    Key features:
    - Adversarial state perturbations during training
    - Robust policy learning against worst-case states
    - Uncertainty-aware critic
    """
    
    def __init__(
        self,
        agents: Dict[str, nn.Module],
        config: RMAACConfig,
        state_dim: int = 512,
        action_dim: int = 10,
    ):
        self.agents = agents
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Create robust actors and critics for each agent
        self.actors = {
            agent_id: RobustActor(state_dim, action_dim).to(self.device)
            for agent_id in agents.keys()
        }
        
        self.critics = {
            agent_id: RobustCritic(state_dim, action_dim).to(self.device)
            for agent_id in agents.keys()
        }
        
        self.target_critics = {
            agent_id: RobustCritic(state_dim, action_dim).to(self.device)
            for agent_id in agents.keys()
        }
        
        # Copy weights to targets
        for agent_id in agents.keys():
            self.target_critics[agent_id].load_state_dict(
                self.critics[agent_id].state_dict()
            )
        
        # Optimizers
        self.actor_optimizers = {
            agent_id: torch.optim.Adam(
                self.actors[agent_id].parameters(),
                lr=config.learning_rate
            )
            for agent_id in agents.keys()
        }
        
        self.critic_optimizers = {
            agent_id: torch.optim.Adam(
                self.critics[agent_id].parameters(),
                lr=config.learning_rate
            )
            for agent_id in agents.keys()
        }
    
    def train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Perform one training step with adversarial robustness.
        """
        metrics = {}
        
        for agent_id in self.agents.keys():
            # Generate adversarial perturbations
            adv_states = self._adversarial_perturbation(
                states, agent_id
            )
            
            # Update critic with adversarial states
            critic_loss = self._update_critic(
                agent_id, adv_states, actions, rewards, next_states, dones
            )
            
            # Update actor
            actor_loss = self._update_actor(agent_id, states)
            
            # Soft update target networks
            self._soft_update(agent_id)
            
            metrics[f"{agent_id}_critic_loss"] = critic_loss
            metrics[f"{agent_id}_actor_loss"] = actor_loss
        
        return metrics
    
    def _adversarial_perturbation(
        self,
        states: torch.Tensor,
        agent_id: str,
    ) -> torch.Tensor:
        """
        Generate adversarial state perturbations.
        
        Find worst-case states within epsilon ball that minimize Q-value.
        """
        states = states.clone().detach().requires_grad_(True)
        
        for _ in range(self.config.n_adversarial_steps):
            action, _ = self.actors[agent_id].sample(states)
            q_value = self.critics[agent_id](states, action)
            
            # Gradient of Q w.r.t. state (we want to minimize Q)
            grad = torch.autograd.grad(q_value.sum(), states)[0]
            
            # FGSM-style perturbation
            perturbation = self.config.adversarial_epsilon * grad.sign()
            states = (states - perturbation).detach().requires_grad_(True)
        
        return states.detach()
    
    def _update_critic(
        self,
        agent_id: str,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> float:
        """Update critic with TD learning."""
        self.critic_optimizers[agent_id].zero_grad()
        
        # Current Q-value
        current_q = self.critics[agent_id](states, actions).squeeze()
        
        # Target Q-value
        with torch.no_grad():
            next_action, next_log_prob = self.actors[agent_id].sample(next_states)
            target_q = self.target_critics[agent_id](next_states, next_action).squeeze()
            target_q = rewards + self.config.gamma * (1 - dones) * (
                target_q - self.config.alpha * next_log_prob
            )
        
        critic_loss = F.mse_loss(current_q, target_q)
        critic_loss.backward()
        self.critic_optimizers[agent_id].step()
        
        return critic_loss.item()
    
    def _update_actor(
        self,
        agent_id: str,
        states: torch.Tensor,
    ) -> float:
        """Update actor to maximize Q-value."""
        self.actor_optimizers[agent_id].zero_grad()
        
        action, log_prob = self.actors[agent_id].sample(states)
        q_value = self.critics[agent_id](states, action).squeeze()
        
        # SAC-style objective
        actor_loss = (self.config.alpha * log_prob - q_value).mean()
        actor_loss.backward()
        self.actor_optimizers[agent_id].step()
        
        return actor_loss.item()
    
    def _soft_update(self, agent_id: str):
        """Soft update target network."""
        for target_param, param in zip(
            self.target_critics[agent_id].parameters(),
            self.critics[agent_id].parameters()
        ):
            target_param.data.copy_(
                self.config.tau * param.data + 
                (1 - self.config.tau) * target_param.data
            )
