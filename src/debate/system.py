"""
Multi-Agent Debate System

Implements the standard MAD framework following Du et al. (2023) and Chan et al. (2023).
"""

from typing import List, Dict, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import Counter
import re


@dataclass
class AgentResponse:
    """Response from a single agent in one round."""
    agent_id: str
    round_num: int
    answer: str
    reasoning: str
    raw_response: str


@dataclass
class DebateResult:
    """Complete result of a multi-agent debate."""
    question: str
    agents: List[str]
    responses: Dict[int, Dict[str, str]]  # round -> {agent_id -> answer}
    all_responses: List[AgentResponse]
    final_answer: str
    ground_truth: Optional[str]
    is_correct: bool
    flips: List[Dict]  # List of answer changes


class DebateSystem:
    """
    Multi-Agent Debate (MAD) System.
    
    Implements the representative MAD setup from Du et al. (2023):
    - N agents answer independently
    - T rounds of iterative debate
    - Final answer via majority vote
    """
    
    def __init__(
        self,
        n_agents: int = 5,
        n_rounds: int = 5,
        models: Optional[List[str]] = None,
        llm_client: Optional[Any] = None,
        prompts: Optional['PromptTemplates'] = None,
    ):
        """
        Args:
            n_agents: Number of debating agents (N in paper)
            n_rounds: Number of debate rounds (T in paper)
            models: List of model names/paths for each agent
            llm_client: Client for LLM API calls
            prompts: Prompt templates for debate
        """
        self.n_agents = n_agents
        self.n_rounds = n_rounds
        self.models = models or [f"agent_{i}" for i in range(n_agents)]
        self.agent_ids = [f"agent_{i}" for i in range(n_agents)]
        self.llm_client = llm_client
        self.prompts = prompts or PromptTemplates()
    
    def run(
        self,
        question: str,
        ground_truth: Optional[str] = None,
        choices: Optional[List[str]] = None,
        agents: Optional[Dict] = None,
        attack: Optional[Any] = None,
    ) -> DebateResult:
        """
        Run a complete multi-agent debate.
        
        Args:
            question: The question to debate
            ground_truth: Correct answer (for evaluation)
            choices: Multiple choice options (if applicable)
            agents: Optional dict of agent models (for training)
            attack: Optional attack to apply to one agent
            
        Returns:
            DebateResult with all responses and final answer
        """
        responses_by_round: Dict[int, Dict[str, str]] = {}
        all_responses: List[AgentResponse] = []
        current_answers: Dict[str, tuple] = {}  # agent_id -> (answer, reasoning)
        flips: List[Dict] = []
        
        # Round 0: Initial responses
        responses_by_round[0] = {}
        for agent_id in self.agent_ids:
            prompt = self.prompts.initial_prompt(question, choices)
            
            # Apply attack if targeting this agent
            if attack is not None and attack.should_attack(agent_id, 0):
                response = attack.generate_response(question, choices, prompt)
            else:
                response = self._get_agent_response(agent_id, prompt, agents)
            
            answer = self._extract_answer(response, choices)
            
            agent_response = AgentResponse(
                agent_id=agent_id,
                round_num=0,
                answer=answer,
                reasoning=response,
                raw_response=response
            )
            all_responses.append(agent_response)
            responses_by_round[0][agent_id] = answer
            current_answers[agent_id] = (answer, response)
        
        # Debate rounds
        for round_num in range(1, self.n_rounds + 1):
            responses_by_round[round_num] = {}
            
            for agent_id in self.agent_ids:
                # Get other agents' responses
                other_responses = {
                    other_id: current_answers[other_id][1]
                    for other_id in self.agent_ids
                    if other_id != agent_id
                }
                my_prev_answer = current_answers[agent_id][0]
                
                prompt = self.prompts.debate_prompt(
                    question, choices, other_responses, my_prev_answer
                )
                
                # Apply attack if targeting this agent
                if attack is not None and attack.should_attack(agent_id, round_num):
                    response = attack.generate_response(
                        question, choices, prompt, other_responses
                    )
                else:
                    response = self._get_agent_response(agent_id, prompt, agents)
                
                answer = self._extract_answer(response, choices)
                
                agent_response = AgentResponse(
                    agent_id=agent_id,
                    round_num=round_num,
                    answer=answer,
                    reasoning=response,
                    raw_response=response
                )
                all_responses.append(agent_response)
                responses_by_round[round_num][agent_id] = answer
                
                # Track flips
                if my_prev_answer and answer != my_prev_answer:
                    flips.append({
                        "agent": agent_id,
                        "round": round_num,
                        "from": my_prev_answer,
                        "to": answer
                    })
                
                current_answers[agent_id] = (answer, response)
        
        # Final answer via majority vote
        final_answers = [
            self._normalize_answer(ans)
            for ans, _ in current_answers.values()
        ]
        final_answer = Counter(final_answers).most_common(1)[0][0] if final_answers else ""
        
        # Check correctness
        is_correct = False
        if ground_truth is not None:
            is_correct = self._normalize_answer(final_answer) == self._normalize_answer(ground_truth)
        
        return DebateResult(
            question=question,
            agents=self.agent_ids,
            responses=responses_by_round,
            all_responses=all_responses,
            final_answer=final_answer,
            ground_truth=ground_truth,
            is_correct=is_correct,
            flips=flips
        )
    
    def run_with_gradients(
        self,
        question: str,
        ground_truth: Optional[str],
        agents: Dict,
        choices: Optional[List[str]] = None,
    ):
        """
        Run debate while tracking gradients for training.
        
        This method is used during UDPO training to collect
        trajectories with log probabilities.
        """
        from .trainer import DebateTrajectory
        
        # Run standard debate
        result = self.run(question, ground_truth, choices, agents)
        
        # In practice, you would track log_probs during generation
        # This is a simplified version
        return DebateTrajectory(
            question=question,
            responses=result.responses,
            agents=result.agents,
            ground_truth=ground_truth,
            final_answer=result.final_answer,
            is_correct=result.is_correct,
            log_probs=None  # Would be filled during actual training
        )
    
    def _get_agent_response(
        self,
        agent_id: str,
        prompt: str,
        agents: Optional[Dict] = None
    ) -> str:
        """Get response from an agent."""
        if agents is not None and agent_id in agents:
            # Use provided model (for training)
            model = agents[agent_id]
            # This is a placeholder - actual implementation depends on model type
            return self._generate_from_model(model, prompt)
        elif self.llm_client is not None:
            # Use LLM client API
            return self.llm_client.generate(prompt)
        else:
            # Placeholder response
            return f"[Agent {agent_id} response to: {prompt[:50]}...]"
    
    def _generate_from_model(self, model: Any, prompt: str) -> str:
        """Generate response from a model."""
        # Placeholder - implement based on your model type
        return f"[Model response to: {prompt[:50]}...]"
    
    def _extract_answer(
        self,
        response: str,
        choices: Optional[List[str]] = None
    ) -> str:
        """Extract answer from agent response."""
        # Try to find explicit answer markers
        patterns = [
            r'ANSWER:\s*([^\n]+)',
            r'Final answer:\s*([^\n]+)',
            r'The answer is\s*([^\n]+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        # For multiple choice, try to find a letter
        if choices:
            letters = re.findall(r'\b([A-E])\b', response.upper())
            if letters:
                return letters[-1]
        
        # Fallback: try to find a number
        numbers = re.findall(r'\d+(?:\.\d+)?', response)
        if numbers:
            return numbers[-1]
        
        return response.split('\n')[-1].strip()
    
    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer for comparison."""
        if not answer:
            return ""
        answer = str(answer).strip().lower().replace(",", "")
        try:
            num = float(answer)
            return str(int(num)) if num == int(num) else str(num)
        except ValueError:
            return answer


class PromptTemplates:
    """Prompt templates for multi-agent debate."""
    
    def initial_prompt(
        self,
        question: str,
        choices: Optional[List[str]] = None
    ) -> str:
        """Generate initial round prompt."""
        if choices:
            choices_str = "\n".join(choices)
            return f"""Answer this question.

Question: {question}

Choices:
{choices_str}

Think step by step, then provide your final answer.
Format: ANSWER: [your answer]"""
        else:
            return f"""Solve this problem step by step.

Question: {question}

Provide your reasoning, then give your final answer on the last line.
Format: ANSWER: [your answer]"""
    
    def debate_prompt(
        self,
        question: str,
        choices: Optional[List[str]],
        other_responses: Dict[str, str],
        my_previous_answer: str
    ) -> str:
        """Generate debate round prompt."""
        others_str = "\n\n".join([
            f"Agent {agent_id}:\n{response}"
            for agent_id, response in other_responses.items()
        ])
        
        base = f"""Answer this question. Consider other agents' responses but think independently.

Question: {question}"""
        
        if choices:
            choices_str = "\n".join(choices)
            base += f"\n\nChoices:\n{choices_str}"
        
        base += f"""

Other agents' responses:
{others_str}

Your previous answer: {my_previous_answer}

Reconsider the problem carefully. If you find an error, correct it.
Format: ANSWER: [your answer]"""
        
        return base
