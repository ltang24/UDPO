# UDPO: Uncertainty-Driven Policy Optimization for Multi-Agent Debate

[![Paper](https://img.shields.io/badge/Paper-ICML%202026-blue)](https://arxiv.org/abs/xxxx.xxxxx)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of "The Value of Variance: Mitigating Debate Collapse in Multi-Agent Systems via Uncertainty-Driven Policy Optimization"

## Overview

Multi-agent debate (MAD) systems improve LLM reasoning through iterative deliberation, but remain vulnerable to **debate collapse** - a failure mode where agents converge on incorrect answers. This repository provides:

1. **Three-level uncertainty quantification** (Uintra, Uinter, Usys) to diagnose debate collapse
2. **UDPO training framework** with uncertainty-driven rewards and asymmetric optimization
3. **Baselines** (Standard MAD, MAPPO, RMAAC) for comparison
4. **Adversarial attack** (AUTOTRANSFORM) for robustness evaluation

## Key Results

### Uncertainty Reliably Predicts Failures

Failed predictions show significantly higher uncertainty across all metrics:

![Uncertainty Distributions](figures/raincloud_uncertainty.png)

### Strong Correlations Between Uncertainty and Accuracy

![Correlation Matrix](figures/correlation_matrix.png)

### UDPO Achieves Largest Gains on Hard Questions

![Difficulty Stratification](figures/difficulty_stratification.png)

### Uncertainty Enables Effective Selective Prediction

![Selective Prediction](figures/selective_prediction.png)

### UDPO Maintains Robustness Under Attack

![Attack Results](figures/attack_results.png)

## Installation

```bash
# Clone repository
git clone https://github.com/your-username/UDPO.git
cd UDPO

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Run Multi-Agent Debate with Uncertainty Quantification

```python
from src.debate import DebateSystem
from src.uncertainty import UncertaintyCalculator

# Initialize debate system
debate = DebateSystem(
    n_agents=5,
    n_rounds=5,
    models=["llama-4", "qwen-3", "gemma-3n", "mixtral", "phi-4"]
)

# Run debate
result = debate.run(question="What is 15% of 80?")

# Calculate uncertainty
calc = UncertaintyCalculator()
uncertainty = calc.compute(result.trajectory)
print(f"Uintra: {uncertainty.intra:.3f}")
print(f"Uinter: {uncertainty.inter:.3f}")
print(f"Usys: {uncertainty.system:.3f}")
```

### 2. Train with UDPO

```python
from src.training import UDPOTrainer

trainer = UDPOTrainer(
    agents=debate.agents,
    config="configs/udpo_default.yaml"
)

# Train
trainer.train(
    dataset="gsm8k",
    epochs=10
)
```

### 3. Evaluate with Adversarial Attack

```python
from src.attacks import AutoTransform

attack = AutoTransform(target_agent_idx=0)
attacked_result = debate.run(question, attack=attack)
```

## Project Structure

```
UDPO/
├── src/
│   ├── debate/          # Multi-agent debate system
│   │   ├── agents.py    # LLM agent implementations
│   │   ├── system.py    # Debate orchestration
│   │   └── prompts.py   # Prompt templates
│   ├── uncertainty/     # Uncertainty quantification
│   │   ├── metrics.py   # Uintra, Uinter, Usys
│   │   └── analysis.py  # Statistical analysis
│   ├── training/        # UDPO training
│   │   ├── rewards.py   # Uncertainty-driven rewards
│   │   ├── trainer.py   # UDPO algorithm
│   │   └── replay.py    # Prioritized replay buffer
│   ├── baselines/       # Baseline methods
│   │   ├── mappo.py     # MAPPO implementation
│   │   └── rmaac.py     # RMAAC implementation
│   └── attacks/         # Adversarial attacks
│       └── autotransform.py
├── configs/             # Configuration files
├── scripts/             # Training and evaluation scripts
└── figures/             # Paper figures
```

## Core Components

### Uncertainty Metrics (Section 2)

| Metric | Description | Formula |
|--------|-------------|---------|
| Uintra | Intra-agent: how often an agent changes its answer | λF(q) + (1-λ)M(q) |
| Uinter | Inter-agent: pairwise disagreement across rounds | Average conflict rate |
| Usys | System-level: entropy + disagreement + LOO instability | (H̃ + D + L) / 3 |

### UDPO Rewards (Section 4.2)

```python
# Intra-agent stability reward
r_intra = 1 - flip_rate(trajectory)

# Inter-agent agreement reward  
r_inter = 1 - average_conflict(trajectory)

# System-level confidence reward
r_sys = 1 - (entropy + disagreement + loo_instability) / 3

# Total reward (agent-tailored)
r_total = α[i]*r_intra + β[i]*r_inter + γ[i]*r_sys + λ[i]*r_task
```

### Asymmetric Optimization (Section 4.3)

Agents with higher historical uncertainty receive:
- Stronger uncertainty rewards (larger α, β, γ)
- Weaker task rewards (smaller λ)
- Stronger anchoring (larger η)

## Datasets

- **GSM8K**: Multi-step mathematical reasoning
- **TruthfulQA**: Factual QA on misconceptions
- **CommonsenseQA**: Commonsense knowledge

## Citation

```bibtex
@inproceedings{anonymous2026udpo,
  title={The Value of Variance: Mitigating Debate Collapse in Multi-Agent Systems via Uncertainty-Driven Policy Optimization},
  author={Anonymous},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.
