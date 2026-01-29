"""
Uncertainty-Driven Policy Optimization (UDPO) Trainer

Implements Algorithm 1 from the paper:
1. Run multi-agent debate to collect trajectories
2. Compute uncertainty-based rewards
3. Update policies with clipped relative-update objective
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import math
from collections import defaultdict

from .rewards import UDPORewardCalculator, AgentTailoredRewardCalculator
from .replay import UncertaintyPrioritizedReplayBuffer


@dataclass
class TrainingConfig:
    """UDPO Training configuration."""
    # Optimization
    learning_rate: float = 1e-5
    batch_size: int = 32
    epochs: int = 10
    warmup_steps: int = 500
    max_grad_norm: float = 1.0
    
    # PPO-style clipping
    clip_epsilon: float = 0.2
    
    # Reward coefficients (base values)
    alpha_base: float = 1.0
    beta_base: float = 1.0
    gamma_base: float = 1.0
    lambda_base: float = 1.0
    eta_base: float = 0.01
    
    # Asymmetric scaling
    kappa: float = 1.5
    
    # Replay buffer
    use_prioritized_replay: bool = True
    replay_buffer_size: int = 10000
    prioritization_eta: float = 1.0
    
    # Reference policy update
    ref_update_interval: int = 100


@dataclass
class DebateTrajectory:
    """A complete debate trajectory."""
    question: str
    responses: Dict[int, Dict[str, str]]  # round -> {agent -> answer}
    agents: List[str]
    ground_truth: str
    final_answer: str
    is_correct: bool
    
    # Log probabilities from the policy
    log_probs: Dict[str, torch.Tensor] = None  # agent -> log_prob tensor


class UDPOTrainer:
    """
    UDPO Trainer implementing Algorithm 1.
    
    Key features:
    1. Uncertainty-driven rewards (r_intra, r_inter, r_sys)
    2. Asymmetric agent-tailored coefficients
    3. Clipped relative-update objective
    4. Uncertainty-prioritized replay
    """
    
    def __init__(
        self,
        agents: Dict[str, nn.Module],  # agent_id -> model
        config: TrainingConfig,
    ):
        """
        Args:
            agents: Dict mapping agent IDs to their policy models
            config: Training configuration
        """
        self.agents = agents
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Move agents to device
        for agent_id, model in self.agents.items():
            model.to(self.device)
        
        # Initialize optimizers (one per agent)
        self.optimizers = {
            agent_id: AdamW(model.parameters(), lr=config.learning_rate)
            for agent_id, model in self.agents.items()
        }
        
        # Reference policies (for KL anchoring)
        self.ref_agents = {
            agent_id: self._copy_model(model)
            for agent_id, model in self.agents.items()
        }
        
        # Reward calculator
        self.reward_calculator = UDPORewardCalculator()
        
        # Replay buffer
        if config.use_prioritized_replay:
            self.replay_buffer = UncertaintyPrioritizedReplayBuffer(
                capacity=config.replay_buffer_size,
                prioritization_eta=config.prioritization_eta
            )
        else:
            self.replay_buffer = None
        
        # Agent-specific coefficients (will be calibrated during warmup)
        self.agent_coefficients = None
        
        # Training state
        self.global_step = 0
        self.epoch = 0
    
    def train(
        self,
        debate_system,  # DebateSystem instance
        dataset: List[Dict],  # List of {question, ground_truth}
        eval_dataset: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Main training loop (Algorithm 1).
        
        Args:
            debate_system: System for running multi-agent debates
            dataset: Training dataset
            eval_dataset: Optional evaluation dataset
            
        Returns:
            Training metrics
        """
        metrics = defaultdict(list)
        
        # Phase 1: Warmup - profile agent uncertainties
        print("Phase 1: Profiling agent uncertainties...")
        agent_profiles = self._warmup_uncertainty_profiling(
            debate_system, 
            dataset[:len(dataset) // 10]  # Use 10% for profiling
        )
        
        # Calibrate agent-tailored coefficients
        self.agent_coefficients = AgentTailoredRewardCalculator.calibrate_coefficients(
            agent_profiles,
            base_alpha=self.config.alpha_base,
            base_beta=self.config.beta_base,
            base_gamma=self.config.gamma_base,
            base_lambda=self.config.lambda_base,
            base_eta=self.config.eta_base,
            kappa=self.config.kappa,
        )
        
        # Create agent-tailored reward calculator
        self.tailored_reward = AgentTailoredRewardCalculator(
            self.agent_coefficients,
            kappa=self.config.kappa
        )
        
        print(f"Agent coefficients calibrated: {self.agent_coefficients}")
        
        # Phase 2: Main training loop
        print("\nPhase 2: UDPO Training...")
        for epoch in range(self.config.epochs):
            self.epoch = epoch
            epoch_metrics = self._train_epoch(debate_system, dataset)
            
            for key, value in epoch_metrics.items():
                metrics[key].append(value)
            
            # Evaluation
            if eval_dataset is not None:
                eval_metrics = self._evaluate(debate_system, eval_dataset)
                print(f"Epoch {epoch+1}/{self.config.epochs}: "
                      f"Train Acc={epoch_metrics['accuracy']:.3f}, "
                      f"Eval Acc={eval_metrics['accuracy']:.3f}, "
                      f"Usys={eval_metrics['avg_usys']:.3f}")
            else:
                print(f"Epoch {epoch+1}/{self.config.epochs}: "
                      f"Train Acc={epoch_metrics['accuracy']:.3f}")
        
        return dict(metrics)
    
    def _warmup_uncertainty_profiling(
        self,
        debate_system,
        warmup_data: List[Dict]
    ) -> Dict[str, Dict[str, float]]:
        """
        Profile each agent's uncertainty during warmup phase.
        
        Returns:
            Dict[agent_id -> {u_intra, u_inter, u_sys, loo}]
        """
        from ..uncertainty import UncertaintyCalculator
        
        calc = UncertaintyCalculator()
        agent_uncertainties = {
            agent_id: {"u_intra": [], "u_inter": [], "u_sys": [], "loo": []}
            for agent_id in self.agents.keys()
        }
        
        for item in warmup_data:
            # Run debate without training
            trajectory = debate_system.run(
                question=item["question"],
                ground_truth=item.get("ground_truth")
            )
            
            # Compute uncertainties
            traj_obj = self._convert_to_trajectory_obj(trajectory)
            uncertainty = calc.compute(traj_obj)
            
            # Accumulate per-agent uncertainties
            for i, agent_id in enumerate(list(self.agents.keys())):
                if uncertainty.per_agent_intra and i < len(uncertainty.per_agent_intra):
                    agent_uncertainties[agent_id]["u_intra"].append(
                        uncertainty.per_agent_intra[i]
                    )
                agent_uncertainties[agent_id]["u_inter"].append(uncertainty.inter)
                agent_uncertainties[agent_id]["u_sys"].append(uncertainty.system)
                agent_uncertainties[agent_id]["loo"].append(uncertainty.loo_instability)
        
        # Average over all trajectories
        profiles = {}
        for agent_id, metrics in agent_uncertainties.items():
            profiles[agent_id] = {
                key: sum(values) / len(values) if values else 0.0
                for key, values in metrics.items()
            }
        
        return profiles
    
    def _train_epoch(
        self,
        debate_system,
        dataset: List[Dict]
    ) -> Dict[str, float]:
        """Run one training epoch."""
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        # Shuffle dataset
        import random
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        
        # Process in batches
        for batch_start in range(0, len(indices), self.config.batch_size):
            batch_indices = indices[batch_start:batch_start + self.config.batch_size]
            batch_data = [dataset[i] for i in batch_indices]
            
            # Collect trajectories
            trajectories = []
            for item in batch_data:
                traj = debate_system.run_with_gradients(
                    question=item["question"],
                    ground_truth=item.get("ground_truth"),
                    agents=self.agents
                )
                trajectories.append(traj)
                
                # Add to replay buffer
                if self.replay_buffer is not None:
                    self.replay_buffer.add(traj)
            
            # Sample from replay buffer if enabled
            if self.replay_buffer is not None and len(self.replay_buffer) > self.config.batch_size:
                replay_trajectories = self.replay_buffer.sample(
                    self.config.batch_size // 2
                )
                trajectories.extend(replay_trajectories)
            
            # Compute loss and update
            batch_loss = self._update_step(trajectories)
            total_loss += batch_loss
            
            # Track accuracy
            for traj in trajectories[:len(batch_data)]:  # Only count original batch
                if traj.is_correct:
                    total_correct += 1
                total_samples += 1
            
            self.global_step += 1
            
            # Update reference policies periodically
            if self.global_step % self.config.ref_update_interval == 0:
                self._update_reference_policies()
        
        return {
            "loss": total_loss / max(1, len(indices) // self.config.batch_size),
            "accuracy": total_correct / max(1, total_samples),
        }
    
    def _update_step(self, trajectories: List[DebateTrajectory]) -> float:
        """
        Perform one update step using UDPO objective (Eq. 6).
        
        L_UDPO^(i)(θ) = E[ℓ_clip^(i)] - η^(i) * E[ℓ_anchor^(i)]
        """
        total_loss = 0.0
        
        for agent_id, model in self.agents.items():
            model.train()
            self.optimizers[agent_id].zero_grad()
            
            agent_loss = 0.0
            
            for traj in trajectories:
                # Skip if agent didn't participate
                if traj.log_probs is None or agent_id not in traj.log_probs:
                    continue
                
                # Current policy log prob
                log_prob = traj.log_probs[agent_id]
                
                # Reference policy log prob
                with torch.no_grad():
                    ref_log_prob = self._get_ref_log_prob(agent_id, traj)
                
                # Likelihood ratio (Eq. 5)
                ratio = torch.exp(log_prob - ref_log_prob)
                
                # Compute advantage (Eq. 9)
                reward = self.tailored_reward.compute_agent_reward(
                    agent_id,
                    traj.responses,
                    traj.agents,
                    traj.ground_truth,
                    traj.final_answer
                )
                
                # Batch baseline (simple mean)
                baseline = sum(
                    self.tailored_reward.compute_agent_reward(
                        agent_id, t.responses, t.agents, t.ground_truth, t.final_answer
                    )
                    for t in trajectories
                ) / len(trajectories)
                
                advantage = reward - baseline
                
                # Clipped surrogate (Eq. 7)
                clipped_ratio = torch.clamp(
                    ratio,
                    1 - self.config.clip_epsilon,
                    1 + self.config.clip_epsilon
                )
                surrogate = -torch.min(
                    ratio * advantage,
                    clipped_ratio * advantage
                )
                
                # KL anchoring (Eq. 8)
                eta = self.agent_coefficients[agent_id].get("eta", self.config.eta_base)
                kl_penalty = eta * F.kl_div(
                    log_prob.unsqueeze(0),
                    ref_log_prob.unsqueeze(0),
                    reduction='batchmean',
                    log_target=True
                )
                
                agent_loss += surrogate.mean() + kl_penalty
            
            if agent_loss > 0:
                agent_loss = agent_loss / len(trajectories)
                agent_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    self.config.max_grad_norm
                )
                
                self.optimizers[agent_id].step()
                total_loss += agent_loss.item()
        
        return total_loss / len(self.agents)
    
    def _evaluate(
        self,
        debate_system,
        eval_dataset: List[Dict]
    ) -> Dict[str, float]:
        """Evaluate current policies."""
        from ..uncertainty import UncertaintyCalculator
        
        calc = UncertaintyCalculator()
        
        total_correct = 0
        total_usys = 0.0
        
        for agent in self.agents.values():
            agent.eval()
        
        with torch.no_grad():
            for item in eval_dataset:
                result = debate_system.run(
                    question=item["question"],
                    ground_truth=item.get("ground_truth"),
                    agents=self.agents
                )
                
                if result.is_correct:
                    total_correct += 1
                
                traj_obj = self._convert_to_trajectory_obj(result)
                uncertainty = calc.compute(traj_obj)
                total_usys += uncertainty.system
        
        return {
            "accuracy": total_correct / len(eval_dataset),
            "avg_usys": total_usys / len(eval_dataset),
        }
    
    def _copy_model(self, model: nn.Module) -> nn.Module:
        """Create a deep copy of a model."""
        import copy
        return copy.deepcopy(model)
    
    def _update_reference_policies(self):
        """Update reference policies to current policies."""
        for agent_id, model in self.agents.items():
            self.ref_agents[agent_id].load_state_dict(model.state_dict())
    
    def _get_ref_log_prob(self, agent_id: str, traj: DebateTrajectory) -> torch.Tensor:
        """Get log probability from reference policy."""
        # This is a placeholder - actual implementation depends on model architecture
        # In practice, you would run the reference model on the trajectory
        return traj.log_probs[agent_id].detach()
    
    def _convert_to_trajectory_obj(self, result) -> 'DebateTrajectory':
        """Convert debate result to trajectory object for uncertainty calculation."""
        from ..uncertainty import DebateTrajectory as UncertaintyTrajectory
        
        return UncertaintyTrajectory(
            question=result.question,
            agents=result.agents,
            responses=result.responses,
            ground_truth=result.ground_truth,
            final_answer=result.final_answer,
        )
    
    def save_checkpoint(self, path: str):
        """Save training checkpoint."""
        checkpoint = {
            "agents": {
                agent_id: model.state_dict()
                for agent_id, model in self.agents.items()
            },
            "optimizers": {
                agent_id: opt.state_dict()
                for agent_id, opt in self.optimizers.items()
            },
            "agent_coefficients": self.agent_coefficients,
            "global_step": self.global_step,
            "epoch": self.epoch,
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        for agent_id, state_dict in checkpoint["agents"].items():
            if agent_id in self.agents:
                self.agents[agent_id].load_state_dict(state_dict)
        
        for agent_id, state_dict in checkpoint["optimizers"].items():
            if agent_id in self.optimizers:
                self.optimizers[agent_id].load_state_dict(state_dict)
        
        self.agent_coefficients = checkpoint.get("agent_coefficients")
        self.global_step = checkpoint.get("global_step", 0)
        self.epoch = checkpoint.get("epoch", 0)
        
        # Recreate tailored reward calculator
        if self.agent_coefficients:
            self.tailored_reward = AgentTailoredRewardCalculator(
                self.agent_coefficients,
                kappa=self.config.kappa
            )
