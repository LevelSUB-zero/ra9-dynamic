"""
Action Schema for Smart NN Meta-Controller

Defines the structured action space and encoder/decoder for converting
between neural network outputs and pipeline control commands.
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Action:
    """Structured action output from Smart NN"""
    agent_list: List[str] = field(default_factory=list)
    depth_budget: int = 1
    time_budgets: Dict[str, int] = field(default_factory=dict)
    early_exit_threshold_bias: float = 0.0
    do_memory_fetch: bool = True
    require_council: bool = True
    exploration_noise: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "agent_list": self.agent_list,
            "depth_budget": self.depth_budget,
            "time_budgets": self.time_budgets,
            "early_exit_threshold_bias": self.early_exit_threshold_bias,
            "do_memory_fetch": self.do_memory_fetch,
            "require_council": self.require_council,
            "exploration_noise": self.exploration_noise
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Action":
        """Create from dictionary"""
        return cls(
            agent_list=data.get("agent_list", []),
            depth_budget=data.get("depth_budget", 1),
            time_budgets=data.get("time_budgets", {}),
            early_exit_threshold_bias=data.get("early_exit_threshold_bias", 0.0),
            do_memory_fetch=data.get("do_memory_fetch", True),
            require_council=data.get("require_council", True),
            exploration_noise=data.get("exploration_noise", 0.0)
        )


class ActionEncoder:
    """Encodes structured Action into vector for training"""
    
    def __init__(self, agent_vocab: List[str], max_depth: int = 5, max_time_budget: int = 10000):
        """
        Args:
            agent_vocab: List of all possible agent IDs
            max_depth: Maximum depth budget value
            max_time_budget: Maximum time budget in ms (for normalization)
        """
        self.agent_vocab = agent_vocab
        self.agent_to_idx = {agent: i for i, agent in enumerate(agent_vocab)}
        self.max_depth = max_depth
        self.max_time_budget = max_time_budget
    
    def encode(self, action: Action) -> np.ndarray:
        """Encode action to vector"""
        features = []
        
        # Agent selection (multi-label binary)
        agent_selection = np.zeros(len(self.agent_vocab))
        for agent_id in action.agent_list:
            if agent_id in self.agent_to_idx:
                agent_selection[self.agent_to_idx[agent_id]] = 1.0
        features.extend(agent_selection.tolist())
        
        # Depth budget (normalized)
        features.append(action.depth_budget / self.max_depth)
        
        # Time budgets per agent (normalized)
        agent_time_budgets = np.zeros(len(self.agent_vocab))
        for agent_id, time_ms in action.time_budgets.items():
            if agent_id in self.agent_to_idx:
                idx = self.agent_to_idx[agent_id]
                agent_time_budgets[idx] = min(time_ms / self.max_time_budget, 1.0)
        features.extend(agent_time_budgets.tolist())
        
        # Early exit threshold bias (already normalized)
        features.append(action.early_exit_threshold_bias)
        
        # Boolean flags
        features.append(1.0 if action.do_memory_fetch else 0.0)
        features.append(1.0 if action.require_council else 0.0)
        
        # Exploration noise (already normalized)
        features.append(action.exploration_noise)
        
        return np.array(features, dtype=np.float32)
    
    def get_action_dim(self) -> int:
        """Get dimension of encoded action vector"""
        # agent_selection: len(agent_vocab)
        # depth_budget: 1
        # time_budgets: len(agent_vocab)
        # early_exit_bias: 1
        # flags: 2
        # exploration_noise: 1
        return len(self.agent_vocab) * 2 + 1 + 1 + 2 + 1


class ActionDecoder:
    """Decodes neural network output vector to structured Action"""
    
    def __init__(self, agent_vocab: List[str], max_depth: int = 5, max_time_budget: int = 10000,
                 agent_selection_threshold: float = 0.5,
                 top2_min_prob: float = 0.65,
                 top2_gap: float = 0.15,
                 max_selected_agents: int = 2):
        """
        Args:
            agent_vocab: List of all possible agent IDs
            max_depth: Maximum depth budget value
            max_time_budget: Maximum time budget in ms
            agent_selection_threshold: Threshold for agent selection (sigmoid output)
            top2_min_prob: Minimum probability required to include the 2nd agent
            top2_gap: Minimum gap between 2nd and 3rd probs to include 2nd agent
            max_selected_agents: Upper bound on number of agents to output (>=1)
        """
        self.agent_vocab = agent_vocab
        self.max_depth = max_depth
        self.max_time_budget = max_time_budget
        self.agent_selection_threshold = agent_selection_threshold
        self.top2_min_prob = top2_min_prob
        self.top2_gap = top2_gap
        self.max_selected_agents = max(1, max_selected_agents)
    
    def decode(self, output_vector: np.ndarray) -> Action:
        """Decode network output to Action"""
        idx = 0
        
        # Agent selection (multi-label)
        n_agents = len(self.agent_vocab)
        agent_logits = output_vector[idx:idx+n_agents]
        idx += n_agents
        
        # Apply sigmoid and threshold
        agent_probs = 1.0 / (1.0 + np.exp(-np.clip(agent_logits, -10, 10)))  # Safe sigmoid
        
        # Top-k selection logic
        sorted_indices = np.argsort(agent_probs)[::-1]  # Descending order
        selected_indices = [sorted_indices[0]]
        
        if self.max_selected_agents >= 2 and len(sorted_indices) > 1:
            second_idx = sorted_indices[1]
            third_prob = agent_probs[sorted_indices[2]] if len(sorted_indices) > 2 else 0.0
            second_prob = agent_probs[second_idx]
            if (second_prob >= max(self.agent_selection_threshold, self.top2_min_prob) and
                (second_prob - third_prob) >= self.top2_gap):
                selected_indices.append(second_idx)
        
        # Map indices to agent IDs
        selected_agents = [self.agent_vocab[i] for i in selected_indices[:self.max_selected_agents]]
        
        # Depth budget
        depth_logit = output_vector[idx]
        idx += 1
        depth_prob = 1.0 / (1.0 + np.exp(-np.clip(depth_logit, -10, 10)))
        depth_budget = max(1, int(np.round(depth_prob * (self.max_depth - 1) + 1)))
        
        # Time budgets per agent
        time_logits = output_vector[idx:idx+n_agents]
        idx += n_agents
        time_probs = 1.0 / (1.0 + np.exp(-np.clip(time_logits, -10, 10)))
        time_budgets = {}
        for i, agent_id in enumerate(selected_agents):
            agent_idx = self.agent_vocab.index(agent_id)
            time_ms = int(time_probs[agent_idx] * self.max_time_budget)
            if time_ms > 0:
                time_budgets[agent_id] = time_ms
        
        # Early exit threshold bias
        early_exit_bias = np.tanh(output_vector[idx])
        idx += 1
        
        # Boolean flags
        do_memory_fetch = output_vector[idx] > 0.0
        idx += 1
        require_council = output_vector[idx] > 0.0
        idx += 1
        
        # Exploration noise
        exploration_noise = max(0.0, min(1.0, output_vector[idx]))
        idx += 1
        
        return Action(
            agent_list=selected_agents,
            depth_budget=depth_budget,
            time_budgets=time_budgets,
            early_exit_threshold_bias=early_exit_bias,
            do_memory_fetch=do_memory_fetch,
            require_council=require_council,
            exploration_noise=exploration_noise
        )

