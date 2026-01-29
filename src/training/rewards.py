"""
Uncertainty-Driven Reward Design (Section 4.2)

Implements the three reward components:
- r_intra: Encourages intra-agent stability (Eq. 1)
- r_inter: Encourages inter-agent agreement (Eq. 2)
- r_sys: Encourages system-level confidence (Eq. 3)
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Optional
from collections import Counter


@dataclass
class RewardComponents:
    """Container for all reward components."""
    r_intra: float       # Intra-agent stability reward
    r_inter: float       # Inter-agent agreement reward
    r_sys: float         # System-level confidence reward
    r_task: float        # Task reward (correctness)
    r_total: float       # Total weighted reward
    
    # Component details
    flip_penalty: float
    conflict_penalty: float
    entropy_penalty: float
    disagreement_penalty: float
    loo_penalty: float


class UDPORewardCalculator:
    """
    Computes uncertainty-driven rewards for UDPO training.
    
    Based on Section 4.2:
    - r_intra(τ) = 1 - flip_rate (Eq. 1)
    - r_inter(τ) = 1 - conflict_rate (Eq. 2)  
    - r_sys(τ) = 1 - (H̃ + D + L) / 3 (Eq. 3)
    """
    
    def __init__(
        self,
        alpha: float = 1.0,   # weight for r_intra
        beta: float = 1.0,    # weight for r_inter
        gamma: float = 1.0,   # weight for r_sys
        lambda_task: float = 1.0,  # weight for r_task
    ):
        """
        Args:
            alpha: Weight for intra-agent stability reward
            beta: Weight for inter-agent agreement reward
            gamma: Weight for system-level confidence reward
            lambda_task: Weight for task (correctness) reward
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lambda_task = lambda_task
    
    def compute(
        self,
        trajectory: Dict[int, Dict[str, str]],  # round -> {agent -> answer}
        agents: List[str],
        ground_truth: Optional[str] = None,
        final_answer: Optional[str] = None,
    ) -> RewardComponents:
        """
        Compute all reward components for a debate trajectory.
        
        Args:
            trajectory: Dict mapping round -> {agent_id -> answer}
            agents: List of agent IDs
            ground_truth: Correct answer (for task reward)
            final_answer: Final consensus answer
            
        Returns:
            RewardComponents with all computed rewards
        """
        N = len(agents)
        T = max(trajectory.keys()) if trajectory else 0
        
        # ===== Intra-agent Stability Reward (Eq. 1) =====
        r_intra, flip_penalty = self._compute_intra_reward(trajectory, agents, N, T)
        
        # ===== Inter-agent Agreement Reward (Eq. 2) =====
        r_inter, conflict_penalty = self._compute_inter_reward(trajectory, agents, N, T)
        
        # ===== System-level Confidence Reward (Eq. 3) =====
        r_sys, entropy_pen, disagree_pen, loo_pen = self._compute_sys_reward(
            trajectory, agents, T
        )
        
        # ===== Task Reward =====
        r_task = self._compute_task_reward(final_answer, ground_truth)
        
        # ===== Total Reward (Eq. 4) =====
        r_total = (
            self.alpha * r_intra +
            self.beta * r_inter +
            self.gamma * r_sys +
            self.lambda_task * r_task
        )
        
        return RewardComponents(
            r_intra=r_intra,
            r_inter=r_inter,
            r_sys=r_sys,
            r_task=r_task,
            r_total=r_total,
            flip_penalty=flip_penalty,
            conflict_penalty=conflict_penalty,
            entropy_penalty=entropy_pen,
            disagreement_penalty=disagree_pen,
            loo_penalty=loo_pen,
        )
    
    def _compute_intra_reward(
        self,
        trajectory: Dict,
        agents: List[str],
        N: int,
        T: int
    ) -> tuple:
        """
        Compute intra-agent stability reward (Eq. 1).
        
        r_intra(τ) = 1 - (1/N(T-1)) * Σ_i Σ_t 1[a_t^i ≠ a_{t+1}^i]
        """
        if T == 0 or N == 0:
            return 1.0, 0.0
        
        total_flips = 0
        
        for agent in agents:
            answers = []
            for t in range(T + 1):
                if t in trajectory and agent in trajectory[t]:
                    answers.append(self._normalize(trajectory[t][agent]))
            
            # Count flips
            for i in range(len(answers) - 1):
                if answers[i] != answers[i + 1]:
                    total_flips += 1
        
        max_flips = N * T
        flip_rate = total_flips / max_flips if max_flips > 0 else 0.0
        
        return 1.0 - flip_rate, flip_rate
    
    def _compute_inter_reward(
        self,
        trajectory: Dict,
        agents: List[str],
        N: int,
        T: int
    ) -> tuple:
        """
        Compute inter-agent agreement reward (Eq. 2).
        
        r_inter(τ) = 1 - (1/T+1) * Σ_t (2/N(N-1)) * Σ_{i<j} 1[a_t^i ≠ a_t^j]
        """
        if N < 2:
            return 1.0, 0.0
        
        total_conflict_rate = 0.0
        num_rounds = 0
        
        for t in range(T + 1):
            if t not in trajectory:
                continue
            
            round_answers = trajectory[t]
            agents_this_round = [a for a in agents if a in round_answers]
            
            if len(agents_this_round) < 2:
                continue
            
            # Count pairwise conflicts
            conflicts = 0
            pairs = 0
            for i, agent_i in enumerate(agents_this_round):
                for agent_j in agents_this_round[i + 1:]:
                    pairs += 1
                    if self._normalize(round_answers[agent_i]) != \
                       self._normalize(round_answers[agent_j]):
                        conflicts += 1
            
            if pairs > 0:
                total_conflict_rate += conflicts / pairs
                num_rounds += 1
        
        avg_conflict = total_conflict_rate / num_rounds if num_rounds > 0 else 0.0
        return 1.0 - avg_conflict, avg_conflict
    
    def _compute_sys_reward(
        self,
        trajectory: Dict,
        agents: List[str],
        T: int
    ) -> tuple:
        """
        Compute system-level confidence reward (Eq. 3).
        
        r_sys(τ) = 1 - (H̃(τ) + D(τ) + L(τ)) / 3
        """
        # Normalized entropy
        all_answers = []
        for round_responses in trajectory.values():
            for answer in round_responses.values():
                all_answers.append(self._normalize(answer))
        
        if not all_answers:
            return 0.0, 1.0, 1.0, 1.0
        
        counter = Counter(all_answers)
        K = len(counter)
        
        if K <= 1:
            entropy = 0.0
        else:
            total = len(all_answers)
            entropy = 0.0
            for count in counter.values():
                p = count / total
                if p > 0:
                    entropy -= p * math.log2(p)
            entropy /= math.log2(K)
        
        # Final disagreement
        if T in trajectory:
            final_answers = [self._normalize(a) for a in trajectory[T].values()]
            disagreement = 0.0 if len(set(final_answers)) == 1 else 1.0
        else:
            disagreement = 1.0
        
        # Leave-one-out instability
        if T in trajectory:
            final = trajectory[T]
            final_agents = [a for a in agents if a in final]
            N = len(final_agents)
            
            if N >= 2:
                all_final = [self._normalize(final[a]) for a in final_agents]
                full_majority = Counter(all_final).most_common(1)[0][0]
                
                loo_changes = 0
                for i in range(N):
                    loo_answers = [all_final[j] for j in range(N) if j != i]
                    loo_majority = Counter(loo_answers).most_common(1)[0][0]
                    if loo_majority != full_majority:
                        loo_changes += 1
                
                loo_instability = loo_changes / N
            else:
                loo_instability = 0.0
        else:
            loo_instability = 1.0
        
        r_sys = 1.0 - (entropy + disagreement + loo_instability) / 3
        
        return r_sys, entropy, disagreement, loo_instability
    
    def _compute_task_reward(
        self,
        final_answer: Optional[str],
        ground_truth: Optional[str]
    ) -> float:
        """
        Compute task (correctness) reward.
        
        r_task(τ) = 1[ŷ(τ) = y*]
        """
        if final_answer is None or ground_truth is None:
            return 0.0
        
        return 1.0 if self._normalize(final_answer) == self._normalize(ground_truth) else 0.0
    
    def _normalize(self, answer: str) -> str:
        """Normalize answer for comparison."""
        if not answer:
            return ""
        answer = str(answer).strip().lower().replace(",", "")
        try:
            num = float(answer)
            return str(int(num)) if num == int(num) else str(num)
        except ValueError:
            return answer


class AgentTailoredRewardCalculator(UDPORewardCalculator):
    """
    Agent-tailored reward calculator with asymmetric coefficients.
    
    Based on Section 4.3: Different agents receive different coefficient 
    values based on their individual uncertainty profiles.
    """
    
    def __init__(
        self,
        agent_coefficients: Dict[str, Dict[str, float]],
        kappa: float = 1.5,
    ):
        """
        Args:
            agent_coefficients: Dict[agent_id -> {alpha, beta, gamma, lambda, eta}]
            kappa: Scaling factor for asymmetric weighting
        """
        super().__init__()
        self.agent_coefficients = agent_coefficients
        self.kappa = kappa
    
    def compute_agent_reward(
        self,
        agent_id: str,
        trajectory: Dict[int, Dict[str, str]],
        agents: List[str],
        ground_truth: Optional[str] = None,
        final_answer: Optional[str] = None,
    ) -> float:
        """
        Compute total reward for a specific agent using their tailored coefficients.
        
        Based on Eq. 4:
        r_UDPO^(i)(τ) = α^(i)*r_intra + β^(i)*r_inter + γ^(i)*r_sys + λ^(i)*r_task
        """
        # Get base rewards (same for all agents)
        base_rewards = self.compute(trajectory, agents, ground_truth, final_answer)
        
        # Get agent-specific coefficients
        if agent_id in self.agent_coefficients:
            coef = self.agent_coefficients[agent_id]
            alpha = coef.get("alpha", 1.0)
            beta = coef.get("beta", 1.0)
            gamma = coef.get("gamma", 1.0)
            lambda_task = coef.get("lambda", 1.0)
        else:
            alpha = beta = gamma = lambda_task = 1.0
        
        # Compute agent-tailored total reward
        r_total = (
            alpha * base_rewards.r_intra +
            beta * base_rewards.r_inter +
            gamma * base_rewards.r_sys +
            lambda_task * base_rewards.r_task
        )
        
        return r_total
    
    @staticmethod
    def calibrate_coefficients(
        agent_uncertainty_profiles: Dict[str, Dict[str, float]],
        base_alpha: float = 1.0,
        base_beta: float = 1.0,
        base_gamma: float = 1.0,
        base_lambda: float = 1.0,
        base_eta: float = 0.01,
        kappa: float = 1.5,
    ) -> Dict[str, Dict[str, float]]:
        """
        Calibrate agent-specific coefficients based on uncertainty profiles.
        
        Based on Equations 10-14 in Appendix A.2:
        α^(i) = α_base * (1 + κ * Ū_intra^(i))
        β^(i) = β_base * (1 + κ * Ū_inter^(i))
        γ^(i) = γ_base * (1 + κ * L̄^(i))
        λ^(i) = λ_base / (1 + κ * Ū_sys^(i))
        η^(i) = η_base * (1 + κ * Ū_sys^(i))
        
        Args:
            agent_uncertainty_profiles: Dict[agent_id -> {u_intra, u_inter, u_sys, loo}]
            base_*: Base coefficient values
            kappa: Scaling factor
            
        Returns:
            Dict[agent_id -> {alpha, beta, gamma, lambda, eta}]
        """
        coefficients = {}
        
        for agent_id, profile in agent_uncertainty_profiles.items():
            u_intra = profile.get("u_intra", 0.0)
            u_inter = profile.get("u_inter", 0.0)
            u_sys = profile.get("u_sys", 0.0)
            loo = profile.get("loo", 0.0)
            
            coefficients[agent_id] = {
                "alpha": base_alpha * (1 + kappa * u_intra),
                "beta": base_beta * (1 + kappa * u_inter),
                "gamma": base_gamma * (1 + kappa * loo),
                "lambda": base_lambda / (1 + kappa * u_sys),
                "eta": base_eta * (1 + kappa * u_sys),
            }
        
        return coefficients
