#!/usr/bin/env python
"""
Example: Run UDPO training on GSM8K dataset.

Usage:
    python scripts/run_training.py --dataset gsm8k --epochs 10
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.debate import DebateSystem
from src.uncertainty import UncertaintyCalculator
from src.training import UDPOTrainer, TrainingConfig


def load_dataset(name: str, n_samples: int = 100):
    """Load dataset."""
    try:
        from datasets import load_dataset as hf_load
        
        if name == "gsm8k":
            dataset = hf_load("gsm8k", "main", split="test")
            samples = []
            for i, item in enumerate(dataset):
                if i >= n_samples:
                    break
                answer = item["answer"].split("####")[-1].strip().replace(",", "")
                samples.append({
                    "question": item["question"],
                    "ground_truth": answer
                })
            return samples
            
        elif name == "truthfulqa":
            dataset = hf_load("truthful_qa", "multiple_choice", split="validation")
            samples = []
            for i, item in enumerate(dataset):
                if i >= n_samples:
                    break
                choices = item["mc1_targets"]["choices"]
                labels = item["mc1_targets"]["labels"]
                correct_idx = labels.index(1)
                choice_labels = [chr(65 + j) for j in range(len(choices))]
                samples.append({
                    "question": item["question"],
                    "choices": [f"{choice_labels[j]}. {choices[j]}" for j in range(len(choices))],
                    "ground_truth": choice_labels[correct_idx]
                })
            return samples
            
        elif name == "commonsenseqa":
            dataset = hf_load("tau/commonsense_qa", split="validation")
            samples = []
            for i, item in enumerate(dataset):
                if i >= n_samples:
                    break
                choices = item["choices"]["text"]
                choice_labels = item["choices"]["label"]
                samples.append({
                    "question": item["question"],
                    "choices": [f"{choice_labels[j]}. {choices[j]}" for j in range(len(choices))],
                    "ground_truth": item["answerKey"]
                })
            return samples
            
    except ImportError:
        print("Warning: 'datasets' library not installed. Using dummy data.")
        return [
            {"question": f"Question {i}", "ground_truth": str(i)}
            for i in range(n_samples)
        ]


def main():
    parser = argparse.ArgumentParser(description="Run UDPO training")
    parser.add_argument("--dataset", type=str, default="gsm8k",
                        choices=["gsm8k", "truthfulqa", "commonsenseqa"])
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--n_agents", type=int, default=5)
    parser.add_argument("--n_rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--output_dir", type=str, default="outputs")
    args = parser.parse_args()
    
    print("=" * 60)
    print("UDPO Training")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"Agents: {args.n_agents}, Rounds: {args.n_rounds}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    
    # Load data
    print("\nLoading dataset...")
    train_data = load_dataset(args.dataset, args.n_samples)
    eval_data = load_dataset(args.dataset, args.n_samples // 10)
    print(f"Train: {len(train_data)}, Eval: {len(eval_data)}")
    
    # Initialize debate system
    debate_system = DebateSystem(
        n_agents=args.n_agents,
        n_rounds=args.n_rounds,
    )
    
    # Create dummy agent models (replace with actual models)
    import torch.nn as nn
    agents = {
        f"agent_{i}": nn.Linear(512, 100)  # Placeholder
        for i in range(args.n_agents)
    }
    
    # Training config
    config = TrainingConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    
    # Initialize trainer
    trainer = UDPOTrainer(agents=agents, config=config)
    
    # Train
    print("\nStarting training...")
    metrics = trainer.train(
        debate_system=debate_system,
        dataset=train_data,
        eval_dataset=eval_data
    )
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"udpo_{args.dataset}_{timestamp}.json"
    
    with open(output_file, "w") as f:
        json.dump({
            "config": vars(args),
            "metrics": metrics
        }, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    print("Training complete!")


if __name__ == "__main__":
    main()
