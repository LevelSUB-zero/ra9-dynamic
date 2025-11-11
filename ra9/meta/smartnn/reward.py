"""
Reward Function for Smart NN

Computes reward from job outcomes for offline RL training and online learning.
"""

from typing import Dict, Any
from ra9.config import get_config


def compute_reward(outcome: Dict[str, Any], weights: Optional[Dict[str, float]] = None) -> float:
    """
    Compute reward from job outcome
    
    Args:
        outcome: Dictionary with:
            - correctness_score: float [0, 1] (from verifier/approved)
            - latency_ms: float (processing time in milliseconds)
            - tokens_used: int (number of tokens consumed)
            - safety_penalty: float (0.0 or 1.0 if safety flag triggered)
            - privacy_penalty: float (0.0 or 1.0 if privacy violation)
            - latency_target: float (target latency in ms, default 60000)
            - token_budget: int (token budget, default 10000)
        weights: Optional reward weights (uses config if not provided)
        
    Returns:
        Total reward value
    """
    config = get_config()
    
    if weights is None:
        weights = {
            "correctness": config.smartnn_reward_weight_correctness,
            "latency": config.smartnn_reward_weight_latency,
            "cost": config.smartnn_reward_weight_cost,
            "safety": config.smartnn_reward_weight_safety,
            "privacy": config.smartnn_reward_weight_privacy
        }
    
    # Extract components
    correctness_score = outcome.get("correctness_score", 0.0)
    latency_ms = outcome.get("latency_ms", 0.0)
    tokens_used = outcome.get("tokens_used", 0)
    safety_penalty = outcome.get("safety_penalty", 0.0)
    privacy_penalty = outcome.get("privacy_penalty", 0.0)
    
    # Latency target and token budget
    latency_target = outcome.get("latency_target", 60000.0)
    token_budget = outcome.get("token_budget", 10000)
    
    # Compute penalties
    latency_penalty = min(latency_ms / latency_target, 1.0) if latency_target > 0 else 0.0
    token_cost_penalty = min(tokens_used / token_budget, 1.0) if token_budget > 0 else 0.0
    
    # Total reward
    reward = (
        weights["correctness"] * correctness_score -
        weights["latency"] * latency_penalty -
        weights["cost"] * token_cost_penalty -
        weights["safety"] * safety_penalty -
        weights["privacy"] * privacy_penalty
    )
    
    return reward


def compute_reward_components(outcome: Dict[str, Any]) -> Dict[str, float]:
    """
    Compute individual reward components (for logging/debugging)
    
    Returns:
        Dictionary with individual components
    """
    correctness_score = outcome.get("correctness_score", 0.0)
    latency_ms = outcome.get("latency_ms", 0.0)
    tokens_used = outcome.get("tokens_used", 0)
    safety_penalty = outcome.get("safety_penalty", 0.0)
    privacy_penalty = outcome.get("privacy_penalty", 0.0)
    
    latency_target = outcome.get("latency_target", 60000.0)
    token_budget = outcome.get("token_budget", 10000)
    
    latency_penalty = min(latency_ms / latency_target, 1.0) if latency_target > 0 else 0.0
    token_cost_penalty = min(tokens_used / token_budget, 1.0) if token_budget > 0 else 0.0
    
    total_reward = compute_reward(outcome)
    
    return {
        "correctness_score": correctness_score,
        "latency_penalty": latency_penalty,
        "token_cost_penalty": token_cost_penalty,
        "safety_penalty": safety_penalty,
        "privacy_penalty": privacy_penalty,
        "total_reward": total_reward
    }

