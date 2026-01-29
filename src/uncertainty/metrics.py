"""
Uncertainty Quantification for Multi-Agent Debate (Section 2)

Three-level uncertainty metrics:
- Uintra: Intra-agent uncertainty (individual reasoning instability)
- Uinter: Inter-agent uncertainty (pairwise disagreement)  
- Usys: System-level uncertainty (output confidence)
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Optional
from collections import Counter
import numpy as np


@dataclass
class UncertaintyMetrics:
    """Container for all uncertainty metrics."""
    intra: float           # Uintra: intra-agent uncertainty
    inter: float           # Uinter: inter-agent uncertainty  
    system: float          # Usys: system-level uncertainty
    
    # Component details
    flip_rate: float       # F(q): answer flip rate
    belief_revision: float # M(q): final vs initial answer difference
    entropy: float         # H̃(q): normalized entropy
    disagreement: float    # D(q): final round disagreement indicator
    loo_instability: float # L(q): leave-one-out instability
    
    # Per-agent details
    per_agent_intra: List[float] = None


@dataclass
class DebateTrajectory:
    """
    Represents a complete debate trajectory for one question.
    
    Attributes:
        question: The input question
        agents: List of agent IDs
        responses: Dict[round][agent] -> answer
        ground_truth: Correct answer (if available)
        final_answer: Majority vote answer
    """
    question: str
    agents: List[str]
    responses: Dict[int, Dict[str, str]]  # round -> {agent_id -> answer}
    ground_truth: Optional[str] = None
    final_answer: Optional[str] = None


class UncertaintyCalculator:
    """
    Computes three-level uncertainty metrics for multi-agent debate.
    
    Based on Section 2 of the paper:
    - Uintra: How often agents change their own answers
    - Uinter: How much agents disagree with each other
    - Usys: Overall system confidence
    """
    
    def __init__(self, lambda_flip: float = 0.5):
        """
        Args:
            lambda_flip: Weight for flip rate vs belief revision in Uintra (default: 0.5)
        """
        self.lambda_flip = lambda_flip
    
    def compute(self, trajectory: DebateTrajectory) -> UncertaintyMetrics:
        """
        Compute all uncertainty metrics for a debate trajectory.
        
        Args:
            trajectory: Complete debate trajectory with all agent responses
            
        Returns:
            UncertaintyMetrics with all computed values
        """
        N = len(trajectory.agents)
        T = max(trajectory.responses.keys())  # number of rounds (0-indexed)
        
        # ===== Intra-agent Uncertainty (Eq. in Section 2) =====
        flip_rate, belief_revision, per_agent_intra = self._compute_intra_agent(
            trajectory, N, T
        )
        u_intra = self.lambda_flip * flip_rate + (1 - self.lambda_flip) * belief_revision
        
        # ===== Inter-agent Uncertainty =====
        u_inter = self._compute_inter_agent(trajectory, N, T)
        
        # ===== System-level Uncertainty (Eq. in Section 2) =====
        entropy = self._compute_normalized_entropy(trajectory)
        disagreement = self._compute_disagreement(trajectory, T)
        loo_instability = self._compute_loo_instability(trajectory, T)
        
        u_sys = (entropy + disagreement + loo_instability) / 3
        
        return UncertaintyMetrics(
            intra=u_intra,
            inter=u_inter,
            system=u_sys,
            flip_rate=flip_rate,
            belief_revision=belief_revision,
            entropy=entropy,
            disagreement=disagreement,
            loo_instability=loo_instability,
            per_agent_intra=per_agent_intra
        )
    
    def _compute_intra_agent(
        self, 
        trajectory: DebateTrajectory, 
        N: int, 
        T: int
    ) -> tuple:
        """
        Compute intra-agent uncertainty components.
        
        F(q) = (1 / N(T-1)) * Σ_i Σ_t 1[a_t^i ≠ a_{t+1}^i]  (flip rate)
        M(q) = (1 / N) * Σ_i 1[a_0^i ≠ a_T^i]  (belief revision)
        """
        total_flips = 0
        total_revisions = 0
        per_agent_intra = []
        
        for agent in trajectory.agents:
            agent_flips = 0
            answers = []
            
            # Collect answers across rounds
            for t in range(T + 1):
                if t in trajectory.responses and agent in trajectory.responses[t]:
                    answers.append(self._normalize_answer(trajectory.responses[t][agent]))
            
            if len(answers) < 2:
                per_agent_intra.append(0.0)
                continue
            
            # Count flips (consecutive answer changes)
            for t in range(len(answers) - 1):
                if answers[t] != answers[t + 1]:
                    agent_flips += 1
                    total_flips += 1
            
            # Check belief revision (initial vs final)
            if answers[0] != answers[-1]:
                total_revisions += 1
            
            # Per-agent intra uncertainty
            max_flips = len(answers) - 1
            per_agent_intra.append(agent_flips / max_flips if max_flips > 0 else 0.0)
        
        # Compute rates
        max_total_flips = N * T
        flip_rate = total_flips / max_total_flips if max_total_flips > 0 else 0.0
        belief_revision = total_revisions / N if N > 0 else 0.0
        
        return flip_rate, belief_revision, per_agent_intra
    
    def _compute_inter_agent(
        self, 
        trajectory: DebateTrajectory, 
        N: int, 
        T: int
    ) -> float:
        """
        Compute inter-agent uncertainty.
        
        C_t(q) = (2 / N(N-1)) * Σ_{i<j} 1[a_t^i ≠ a_t^j]  (conflict at round t)
        Uinter = (1 / T+1) * Σ_t C_t(q)
        """
        if N < 2:
            return 0.0
        
        total_conflict = 0.0
        num_rounds = 0
        
        for t in range(T + 1):
            if t not in trajectory.responses:
                continue
                
            round_answers = trajectory.responses[t]
            agents_this_round = [a for a in trajectory.agents if a in round_answers]
            
            if len(agents_this_round) < 2:
                continue
            
            # Count pairwise conflicts
            conflicts = 0
            pairs = 0
            for i, agent_i in enumerate(agents_this_round):
                for agent_j in agents_this_round[i + 1:]:
                    pairs += 1
                    ans_i = self._normalize_answer(round_answers[agent_i])
                    ans_j = self._normalize_answer(round_answers[agent_j])
                    if ans_i != ans_j:
                        conflicts += 1
            
            if pairs > 0:
                total_conflict += conflicts / pairs
                num_rounds += 1
        
        return total_conflict / num_rounds if num_rounds > 0 else 0.0
    
    def _compute_normalized_entropy(self, trajectory: DebateTrajectory) -> float:
        """
        Compute normalized entropy of answer distribution.
        
        H̃(q) = -1/log(K) * Σ_y p(y|τ) log p(y|τ)
        """
        # Collect all answers across all rounds
        all_answers = []
        for round_responses in trajectory.responses.values():
            for answer in round_responses.values():
                all_answers.append(self._normalize_answer(answer))
        
        if not all_answers:
            return 1.0
        
        # Count answer frequencies
        counter = Counter(all_answers)
        total = len(all_answers)
        K = len(counter)  # number of distinct answers
        
        if K <= 1:
            return 0.0
        
        # Compute entropy
        entropy = 0.0
        for count in counter.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)
        
        # Normalize by maximum entropy
        max_entropy = math.log2(K)
        return entropy / max_entropy if max_entropy > 0 else 0.0
    
    def _compute_disagreement(self, trajectory: DebateTrajectory, T: int) -> float:
        """
        Compute final round disagreement indicator.
        
        D(q) = 1[max_y p(y|τ) < 1]
        Returns 1 if any agent disagrees in final round, 0 if unanimous.
        """
        if T not in trajectory.responses:
            return 1.0
        
        final_answers = [
            self._normalize_answer(ans) 
            for ans in trajectory.responses[T].values()
        ]
        
        if not final_answers:
            return 1.0
        
        # Check if all answers are the same
        return 0.0 if len(set(final_answers)) == 1 else 1.0
    
    def _compute_loo_instability(self, trajectory: DebateTrajectory, T: int) -> float:
        """
        Compute leave-one-out instability.
        
        L(q) = (1/N) * Σ_i 1[ŷ(τ) ≠ ŷ(τ^{-i})]
        
        Measures how often removing one agent changes the majority vote.
        """
        if T not in trajectory.responses:
            return 0.0
        
        final_answers = trajectory.responses[T]
        agents = [a for a in trajectory.agents if a in final_answers]
        N = len(agents)
        
        if N < 2:
            return 0.0
        
        # Get full majority vote
        all_answers = [self._normalize_answer(final_answers[a]) for a in agents]
        full_majority = self._majority_vote(all_answers)
        
        # Check leave-one-out
        instability_count = 0
        for i, agent in enumerate(agents):
            loo_answers = [all_answers[j] for j in range(N) if j != i]
            loo_majority = self._majority_vote(loo_answers)
            if loo_majority != full_majority:
                instability_count += 1
        
        return instability_count / N
    
    def _majority_vote(self, answers: List[str]) -> str:
        """Get majority vote answer."""
        if not answers:
            return ""
        counter = Counter(answers)
        return counter.most_common(1)[0][0]
    
    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer for comparison."""
        if not answer:
            return ""
        # Remove common formatting
        answer = str(answer).strip().lower()
        # Remove commas from numbers
        answer = answer.replace(",", "")
        # Try to normalize numeric answers
        try:
            num = float(answer)
            if num == int(num):
                return str(int(num))
            return str(num)
        except ValueError:
            return answer


def compute_correlation_with_accuracy(
    uncertainties: List[UncertaintyMetrics],
    is_correct: List[bool]
) -> Dict[str, float]:
    """
    Compute Pearson correlation between uncertainty metrics and accuracy.
    
    Args:
        uncertainties: List of uncertainty metrics for each question
        is_correct: List of correctness indicators (True/False)
        
    Returns:
        Dict with correlation coefficients for each metric
    """
    correct_float = [1.0 if c else 0.0 for c in is_correct]
    
    u_intra = [u.intra for u in uncertainties]
    u_inter = [u.inter for u in uncertainties]
    u_sys = [u.system for u in uncertainties]
    
    return {
        "intra_accuracy": _pearson_correlation(u_intra, correct_float),
        "inter_accuracy": _pearson_correlation(u_inter, correct_float),
        "system_accuracy": _pearson_correlation(u_sys, correct_float),
        "intra_inter": _pearson_correlation(u_intra, u_inter),
        "intra_system": _pearson_correlation(u_intra, u_sys),
        "inter_system": _pearson_correlation(u_inter, u_sys),
    }


def _pearson_correlation(x: List[float], y: List[float]) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n == 0 or n != len(y):
        return 0.0
    
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    
    numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    var_x = sum((xi - mean_x) ** 2 for xi in x)
    var_y = sum((yi - mean_y) ** 2 for yi in y)
    
    denominator = math.sqrt(var_x * var_y)
    return numerator / denominator if denominator > 0 else 0.0


def selective_prediction_curve(
    uncertainties: List[UncertaintyMetrics],
    is_correct: List[bool],
    metric: str = "system",
    coverages: List[int] = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
) -> List[Dict]:
    """
    Compute selective prediction accuracy at different coverage levels.
    
    Args:
        uncertainties: List of uncertainty metrics
        is_correct: List of correctness indicators
        metric: Which uncertainty to use ('intra', 'inter', 'system')
        coverages: List of coverage percentages to evaluate
        
    Returns:
        List of {coverage, accuracy, n_questions} dicts
    """
    # Get uncertainty values
    if metric == "intra":
        values = [u.intra for u in uncertainties]
    elif metric == "inter":
        values = [u.inter for u in uncertainties]
    else:
        values = [u.system for u in uncertainties]
    
    # Sort by uncertainty (ascending - keep lowest uncertainty)
    indices = np.argsort(values)
    sorted_correct = [is_correct[i] for i in indices]
    
    results = []
    total = len(sorted_correct)
    
    for coverage in coverages:
        n_keep = int(total * coverage / 100)
        if n_keep == 0:
            continue
        
        subset = sorted_correct[:n_keep]
        accuracy = sum(subset) / len(subset)
        
        results.append({
            "coverage": coverage,
            "accuracy": accuracy,
            "n_questions": n_keep
        })
    
    return results
