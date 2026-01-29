"""
Uncertainty-Driven Replay Buffer (Appendix A.3)

Prioritizes high-uncertainty trajectories during training to 
focus optimization effort on difficult examples.
"""

import random
from typing import List, Optional, Any
from dataclasses import dataclass
import heapq


@dataclass
class ReplayItem:
    """Item in the replay buffer with priority score."""
    trajectory: Any  # DebateTrajectory
    priority: float
    timestamp: int


class UncertaintyPrioritizedReplayBuffer:
    """
    Replay buffer that prioritizes high-uncertainty trajectories.
    
    Based on Appendix A.3:
    - Stores recent debate trajectories
    - Computes composite uncertainty score: U(τ) = α*(1-r_intra) + β*(1-r_inter) + γ*(1-r_sys)
    - Samples with probability p(τ) ∝ U(τ)^η
    """
    
    def __init__(
        self,
        capacity: int = 10000,
        prioritization_eta: float = 1.0,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
    ):
        """
        Args:
            capacity: Maximum number of trajectories to store
            prioritization_eta: Exponent for priority sampling (η in paper)
            alpha, beta, gamma: Weights for uncertainty components
        """
        self.capacity = capacity
        self.prioritization_eta = prioritization_eta
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        self.buffer: List[ReplayItem] = []
        self.timestamp = 0
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def add(self, trajectory: Any):
        """
        Add a trajectory to the buffer.
        
        Args:
            trajectory: DebateTrajectory with responses and rewards
        """
        # Compute priority (uncertainty score)
        priority = self._compute_priority(trajectory)
        
        item = ReplayItem(
            trajectory=trajectory,
            priority=priority,
            timestamp=self.timestamp
        )
        self.timestamp += 1
        
        if len(self.buffer) >= self.capacity:
            # Remove lowest priority item
            min_idx = min(range(len(self.buffer)), key=lambda i: self.buffer[i].priority)
            self.buffer[min_idx] = item
        else:
            self.buffer.append(item)
    
    def sample(self, n: int) -> List[Any]:
        """
        Sample n trajectories weighted by uncertainty priority.
        
        Sampling probability: p(τ) ∝ U(τ)^η
        
        Args:
            n: Number of trajectories to sample
            
        Returns:
            List of sampled trajectories
        """
        if len(self.buffer) == 0:
            return []
        
        n = min(n, len(self.buffer))
        
        # Compute sampling weights
        weights = [item.priority ** self.prioritization_eta for item in self.buffer]
        total_weight = sum(weights)
        
        if total_weight == 0:
            # Uniform sampling if all weights are 0
            indices = random.sample(range(len(self.buffer)), n)
        else:
            # Weighted sampling without replacement
            probabilities = [w / total_weight for w in weights]
            indices = self._weighted_sample_without_replacement(probabilities, n)
        
        return [self.buffer[i].trajectory for i in indices]
    
    def _compute_priority(self, trajectory: Any) -> float:
        """
        Compute composite uncertainty score for prioritization.
        
        U(τ) = α*(1 - r_intra) + β*(1 - r_inter) + γ*(1 - r_sys)
        
        Higher uncertainty = higher priority
        """
        from .rewards import UDPORewardCalculator
        
        calc = UDPORewardCalculator()
        
        try:
            rewards = calc.compute(
                trajectory.responses,
                trajectory.agents,
                trajectory.ground_truth,
                trajectory.final_answer
            )
            
            # Uncertainty = 1 - reward (so higher uncertainty = lower reward)
            priority = (
                self.alpha * (1 - rewards.r_intra) +
                self.beta * (1 - rewards.r_inter) +
                self.gamma * (1 - rewards.r_sys)
            )
            
            return max(0.0, priority)
            
        except Exception:
            # If computation fails, assign medium priority
            return 0.5
    
    def _weighted_sample_without_replacement(
        self,
        probabilities: List[float],
        n: int
    ) -> List[int]:
        """
        Weighted sampling without replacement using reservoir sampling.
        """
        # Use negative log for proper weighted sampling
        import math
        
        keys = []
        for i, p in enumerate(probabilities):
            if p > 0:
                # Key = random^(1/p), equivalent to -log(random)/p for selection
                u = random.random()
                key = u ** (1.0 / p) if p > 0 else 0
                keys.append((key, i))
            else:
                keys.append((0, i))
        
        # Select top n by key
        keys.sort(reverse=True)
        return [idx for _, idx in keys[:n]]
    
    def refresh_priorities(self, reward_calculator=None):
        """
        Refresh priorities for all stored trajectories.
        
        Should be called periodically when policies are updated,
        as the uncertainty values may change.
        """
        if reward_calculator is None:
            from .rewards import UDPORewardCalculator
            reward_calculator = UDPORewardCalculator()
        
        for item in self.buffer:
            item.priority = self._compute_priority(item.trajectory)
    
    def get_statistics(self) -> dict:
        """Get buffer statistics."""
        if not self.buffer:
            return {
                "size": 0,
                "avg_priority": 0.0,
                "min_priority": 0.0,
                "max_priority": 0.0,
            }
        
        priorities = [item.priority for item in self.buffer]
        return {
            "size": len(self.buffer),
            "avg_priority": sum(priorities) / len(priorities),
            "min_priority": min(priorities),
            "max_priority": max(priorities),
        }
    
    def clear(self):
        """Clear the buffer."""
        self.buffer = []
        self.timestamp = 0
