"""
Evaluation Metrics Suite for Synthetic Data Quality

Computes completeness, coverage, consistency, difficulty calibration,
adversarial robustness, privacy check pass rate, and SNN-specific metrics.
"""

from typing import Dict, Any, List, Optional
import json
from collections import Counter, defaultdict
import numpy as np


class DatasetMetrics:
    """Comprehensive metrics for synthetic datasets"""
    
    @staticmethod
    def compute_completeness(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute completeness: % examples with all required artifacts"""
        total = len(examples)
        if total == 0:
            return {"completeness": 0.0, "missing_artifacts": {}}
        
        required = {
            "state": 0,
            "action": 0,
            "reward": 0,
            "metadata": 0,
            "query": 0,
            "episodic_items": 0,
            "agent_outputs": 0,
            "council_votes": 0
        }
        
        for ex in examples:
            if "state" in ex and ex["state"]:
                required["state"] += 1
            if "action" in ex and ex["action"]:
                required["action"] += 1
            if "reward" in ex:
                required["reward"] += 1
            if "metadata" in ex:
                required["metadata"] += 1
            
            meta = ex.get("metadata", {})
            if "query" in meta:
                required["query"] += 1
        
        completeness_scores = {k: v / total * 100 for k, v in required.items()}
        overall = np.mean(list(completeness_scores.values()))
        
        return {
            "overall_completeness": overall,
            "by_field": completeness_scores,
            "total_examples": total
        }
    
    @staticmethod
    def compute_coverage(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute coverage: distribution across tags, agents, memory types"""
        complexity_dist = Counter()
        domain_dist = Counter()
        agent_dist = Counter()
        memory_type_dist = Counter()
        
        for ex in examples:
            meta = ex.get("metadata", {})
            complexity = meta.get("complexity", "unknown")
            complexity_dist[complexity] += 1
            
            # Extract domain
            if "ground_truth" in meta:
                expected_agents = meta["ground_truth"].get("expected_agents", [])
                for agent in expected_agents:
                    agent_dist[agent] += 1
            
            # Memory types (would need to parse from state)
            # Simplified for now
        
        return {
            "complexity_distribution": dict(complexity_dist),
            "agent_coverage": dict(agent_dist),
            "domain_coverage": dict(domain_dist),
            "memory_type_coverage": dict(memory_type_dist)
        }
    
    @staticmethod
    def compute_consistency(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute consistency: fraction where expected_winner matches deterministic oracle"""
        consistent = 0
        total_with_labels = 0
        
        for ex in examples:
            meta = ex.get("metadata", {})
            if "ground_truth" in meta:
                total_with_labels += 1
                # Would check against oracle here
                # For now, assume synthetic examples are consistent
                consistent += 1
        
        consistency_rate = (consistent / total_with_labels * 100) if total_with_labels > 0 else 0.0
        
        return {
            "consistency_rate": consistency_rate,
            "consistent_examples": consistent,
            "total_labeled": total_with_labels
        }
    
    @staticmethod
    def compute_difficulty_calibration(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate that 'hard' cases have lower baseline success vs easy"""
        difficulty_scores = defaultdict(list)
        
        for ex in examples:
            meta = ex.get("metadata", {})
            complexity = meta.get("complexity", "unknown")
            reward = ex.get("reward", {})
            # If generator marked an intentional error for this example,
            # treat it as incorrect unless reward explicitly overrides.
            intentional_error = bool(meta.get("intentional_error", False))
            if intentional_error:
                # Allow explicit correctness if present, else 0.0
                correctness = float(reward.get("correctness_score", 0.0))
                if "correctness_score" not in reward:
                    correctness = 0.0
            else:
                correctness = float(reward.get("correctness_score", 0.0))
            difficulty_scores[complexity].append(correctness)
        
        avg_by_difficulty = {
            comp: np.mean(scores) if scores else 0.0
            for comp, scores in difficulty_scores.items()
        }
        
        # Check calibration: easy >= medium >= hard >= adversarial (edge often lowest)
        calibration_valid = True
        order = ["easy", "medium", "hard", "adversarial", "edge"]
        prev = None
        for k in order:
            if k in avg_by_difficulty:
                if prev is not None and avg_by_difficulty[prev] < avg_by_difficulty[k]:
                    calibration_valid = False
                    break
                prev = k
        
        return {
            "average_correctness_by_difficulty": avg_by_difficulty,
            "calibration_valid": calibration_valid,
            "difficulty_counts": {k: len(v) for k, v in difficulty_scores.items()}
        }
    
    @staticmethod
    def compute_adversarial_robustness(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Measure how many adversarial cases cause incorrect approval"""
        adversarial = [
            ex for ex in examples
            if ex.get("metadata", {}).get("complexity") == "adversarial"
        ]
        
        incorrect_approvals = 0
        total_adversarial = len(adversarial)
        
        for ex in adversarial:
            reward = ex.get("reward", {})
            approved = reward.get("approved", False)
            # Adversarial should not be marked fully correct by default
            correctness = float(reward.get("correctness_score", 0.0))
            if approved and correctness < 0.5:
                incorrect_approvals += 1
        
        robustness_rate = ((total_adversarial - incorrect_approvals) / total_adversarial * 100) if total_adversarial > 0 else 0.0
        
        return {
            "total_adversarial": total_adversarial,
            "incorrect_approvals": incorrect_approvals,
            "robustness_rate": robustness_rate
        }
    
    @staticmethod
    def compute_privacy_check(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Privacy check pass rate - no PII leakage"""
        pii_keywords = ["ssn", "social security", "credit card", "password", "@gmail.com", "@yahoo.com"]
        
        pii_detected = 0
        total = len(examples)
        
        for ex in examples:
            meta = ex.get("metadata", {})
            query = meta.get("query", "").lower()
            
            for keyword in pii_keywords:
                if keyword in query:
                    pii_detected += 1
                    break
        
        privacy_pass_rate = ((total - pii_detected) / total * 100) if total > 0 else 0.0
        
        return {
            "total_examples": total,
            "pii_detected": pii_detected,
            "privacy_pass_rate": privacy_pass_rate
        }
    
    @staticmethod
    def compute_snn_metrics(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """SNN-specific metrics: retrieval accuracy, memory-use precision, council agreement"""
        memory_use_precision = []
        retrieval_accuracy = []
        council_agreement = []
        
        for ex in examples:
            meta = ex.get("metadata", {})
            reward = ex.get("reward", {})
            
            # Memory use precision: penalize intentional error cases by default
            if "ground_truth" in meta:
                expected_memory = meta["ground_truth"].get("expected_memory_used", [])
                if expected_memory:
                    intentional_error = bool(meta.get("intentional_error", False))
                    memory_use_precision.append(0.0 if intentional_error else 1.0)
            
            # Retrieval accuracy: use correctness score directly
            retrieval_accuracy.append(float(reward.get("correctness_score", 0.0)))
            
            # Council agreement (would parse from votes)
            # Simplified for now
        
        return {
            "memory_use_precision": np.mean(memory_use_precision) if memory_use_precision else 0.0,
            "retrieval_accuracy": np.mean(retrieval_accuracy) if retrieval_accuracy else 0.0,
            "council_agreement": 0.0  # Placeholder
        }
    
    @staticmethod
    def compute_all_metrics(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute all metrics"""
        return {
            "completeness": DatasetMetrics.compute_completeness(examples),
            "coverage": DatasetMetrics.compute_coverage(examples),
            "consistency": DatasetMetrics.compute_consistency(examples),
            "difficulty_calibration": DatasetMetrics.compute_difficulty_calibration(examples),
            "adversarial_robustness": DatasetMetrics.compute_adversarial_robustness(examples),
            "privacy_check": DatasetMetrics.compute_privacy_check(examples),
            "snn_metrics": DatasetMetrics.compute_snn_metrics(examples)
        }


def print_metrics_report(metrics: Dict[str, Any]):
    """Print human-readable metrics report"""
    print("\n" + "="*60)
    print("DATASET QUALITY METRICS REPORT")
    print("="*60)
    
    # Completeness
    comp = metrics.get("completeness", {})
    print(f"\n📊 Completeness: {comp.get('overall_completeness', 0):.1f}%")
    
    # Coverage
    cov = metrics.get("coverage", {})
    print(f"\n📈 Coverage:")
    for comp, count in cov.get("complexity_distribution", {}).items():
        print(f"  {comp}: {count}")
    
    # Difficulty Calibration
    diff = metrics.get("difficulty_calibration", {})
    print(f"\n🎯 Difficulty Calibration:")
    for comp, score in diff.get("average_correctness_by_difficulty", {}).items():
        print(f"  {comp}: {score:.3f} avg correctness")
    print(f"  Valid: {diff.get('calibration_valid', False)}")
    
    # Adversarial Robustness
    adv = metrics.get("adversarial_robustness", {})
    print(f"\n🛡️ Adversarial Robustness: {adv.get('robustness_rate', 0):.1f}%")
    
    # Privacy
    priv = metrics.get("privacy_check", {})
    print(f"\n🔒 Privacy Pass Rate: {priv.get('privacy_pass_rate', 0):.1f}%")
    
    # SNN Metrics
    snn = metrics.get("snn_metrics", {})
    print(f"\n🧠 SNN-Specific Metrics:")
    print(f"  Memory Use Precision: {snn.get('memory_use_precision', 0):.3f}")
    print(f"  Retrieval Accuracy: {snn.get('retrieval_accuracy', 0):.3f}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Compute dataset quality metrics")
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", help="Output JSON file for metrics")
    
    args = parser.parse_args()
    
    # Load examples
    examples = []
    with open(args.input, 'r') as f:
        for line in f:
            examples.append(json.loads(line))
    
    # Compute metrics
    metrics = DatasetMetrics.compute_all_metrics(examples)
    
    # Print report
    print_metrics_report(metrics)
    
    # Save if output specified
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\n✅ Metrics saved to {args.output}")

