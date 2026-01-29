#!/usr/bin/env python
"""
Example: Evaluate uncertainty metrics on debate results.

Usage:
    python scripts/evaluate_uncertainty.py --results debate_results.json
"""

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.uncertainty import (
    UncertaintyCalculator,
    DebateTrajectory,
    compute_correlation_with_accuracy,
    selective_prediction_curve
)


def load_results(filepath: str) -> list:
    """Load debate results from JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return data.get("records", data)


def analyze_results(records: list):
    """Analyze uncertainty metrics from debate results."""
    calc = UncertaintyCalculator()
    
    uncertainties = []
    is_correct = []
    
    for record in records:
        # Convert to DebateTrajectory
        traj = DebateTrajectory(
            question=record.get("question", ""),
            agents=record.get("agents", [f"agent_{i}" for i in range(2)]),
            responses=record.get("responses", {}),
            ground_truth=record.get("ground_truth"),
            final_answer=record.get("final_answer"),
        )
        
        # Compute uncertainty
        uncertainty = calc.compute(traj)
        uncertainties.append(uncertainty)
        is_correct.append(record.get("is_correct", False))
    
    return uncertainties, is_correct


def print_analysis(uncertainties: list, is_correct: list):
    """Print uncertainty analysis results."""
    total = len(uncertainties)
    correct = sum(is_correct)
    
    print("\n" + "=" * 60)
    print("UNCERTAINTY ANALYSIS")
    print("=" * 60)
    
    print(f"\nOverall: {correct}/{total} correct ({correct/total:.1%})")
    
    # Average uncertainties
    avg_intra = sum(u.intra for u in uncertainties) / total
    avg_inter = sum(u.inter for u in uncertainties) / total
    avg_sys = sum(u.system for u in uncertainties) / total
    
    print(f"\nAverage Uncertainty:")
    print(f"  Uintra:  {avg_intra:.3f}")
    print(f"  Uinter:  {avg_inter:.3f}")
    print(f"  Usys:    {avg_sys:.3f}")
    
    # Correlations
    print("\n" + "-" * 60)
    print("CORRELATIONS")
    print("-" * 60)
    
    correlations = compute_correlation_with_accuracy(uncertainties, is_correct)
    
    print(f"\nCorrelation with Accuracy:")
    print(f"  Uintra:  {correlations['intra_accuracy']:+.3f}")
    print(f"  Uinter:  {correlations['inter_accuracy']:+.3f}")
    print(f"  Usys:    {correlations['system_accuracy']:+.3f}")
    
    print(f"\nUncertainty Correlations:")
    print(f"  Uintra-Uinter: {correlations['intra_inter']:+.3f}")
    print(f"  Uintra-Usys:   {correlations['intra_system']:+.3f}")
    print(f"  Uinter-Usys:   {correlations['inter_system']:+.3f}")
    
    # Selective prediction
    print("\n" + "-" * 60)
    print("SELECTIVE PREDICTION")
    print("-" * 60)
    
    for metric in ["system", "intra", "inter"]:
        curve = selective_prediction_curve(uncertainties, is_correct, metric)
        print(f"\n{metric.capitalize()}-level:")
        for point in curve:
            print(f"  Coverage {point['coverage']:3d}%: Accuracy {point['accuracy']:.1%}")
    
    # Uncertainty by correctness
    print("\n" + "-" * 60)
    print("UNCERTAINTY BY CORRECTNESS")
    print("-" * 60)
    
    correct_u = [u for u, c in zip(uncertainties, is_correct) if c]
    incorrect_u = [u for u, c in zip(uncertainties, is_correct) if not c]
    
    if correct_u and incorrect_u:
        for metric in ["intra", "inter", "system"]:
            correct_vals = [getattr(u, metric) for u in correct_u]
            incorrect_vals = [getattr(u, metric) for u in incorrect_u]
            
            mean_correct = sum(correct_vals) / len(correct_vals)
            mean_incorrect = sum(incorrect_vals) / len(incorrect_vals)
            
            print(f"\nU{metric}:")
            print(f"  Correct:   {mean_correct:.3f} (n={len(correct_u)})")
            print(f"  Incorrect: {mean_incorrect:.3f} (n={len(incorrect_u)})")
            print(f"  Difference: {mean_incorrect - mean_correct:+.3f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate uncertainty metrics")
    parser.add_argument("--results", type=str, required=True,
                        help="Path to debate results JSON file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for analysis")
    args = parser.parse_args()
    
    print("Loading results...")
    records = load_results(args.results)
    print(f"Loaded {len(records)} records")
    
    print("Analyzing uncertainty...")
    uncertainties, is_correct = analyze_results(records)
    
    print_analysis(uncertainties, is_correct)
    
    if args.output:
        output = {
            "per_question": [
                {
                    "intra": u.intra,
                    "inter": u.inter,
                    "system": u.system,
                    "is_correct": c
                }
                for u, c in zip(uncertainties, is_correct)
            ],
            "correlations": compute_correlation_with_accuracy(uncertainties, is_correct),
            "selective_prediction": {
                metric: selective_prediction_curve(uncertainties, is_correct, metric)
                for metric in ["system", "intra", "inter"]
            }
        }
        
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nAnalysis saved to: {args.output}")


if __name__ == "__main__":
    main()
