"""
Smart NN Model Architecture

Lightweight MLP neural network for predicting routing and control decisions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class SmartNNModel(nn.Module):
    """Lightweight MLP policy network for Smart NN Meta-Controller"""
    
    def __init__(self,
                 state_dim: int,
                 agent_vocab_size: int,
                 hidden_dim: int = 256,
                 output_dim: int = 128):
        """
        Args:
            state_dim: Dimension of input state vector
            agent_vocab_size: Number of possible agents (for multi-label output)
            hidden_dim: Hidden layer dimension
            output_dim: Intermediate output dimension before action heads
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.agent_vocab_size = agent_vocab_size
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.LayerNorm(output_dim)
        )
        
        # Action output heads
        # Agent selection: multi-label binary classification
        self.agent_head = nn.Linear(output_dim, agent_vocab_size)
        
        # Depth budget: regression
        self.depth_head = nn.Linear(output_dim, 1)
        
        # Time budgets: per-agent regression
        self.time_budget_head = nn.Linear(output_dim, agent_vocab_size)
        
        # Early exit threshold bias: regression (tanh activation for [-1, 1])
        self.early_exit_head = nn.Linear(output_dim, 1)
        
        # Boolean flags: binary classification
        self.memory_fetch_head = nn.Linear(output_dim, 1)
        self.require_council_head = nn.Linear(output_dim, 1)
        
        # Exploration noise: regression (sigmoid for [0, 1])
        self.exploration_noise_head = nn.Linear(output_dim, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass
        
        Args:
            state: Input state tensor [batch_size, state_dim]
            
        Returns:
            Tuple of output tensors:
            - agent_logits: [batch_size, agent_vocab_size]
            - depth_logit: [batch_size, 1]
            - time_budgets_logits: [batch_size, agent_vocab_size]
            - early_exit_logit: [batch_size, 1]
            - memory_fetch_logit: [batch_size, 1]
            - require_council_logit: [batch_size, 1]
            - exploration_noise_logit: [batch_size, 1]
        """
        # Backward-compat: pad/truncate input to expected state_dim
        if state.size(1) != self.state_dim:
            if state.size(1) < self.state_dim:
                pad_size = self.state_dim - state.size(1)
                pad = torch.zeros((state.size(0), pad_size), dtype=state.dtype, device=state.device)
                state = torch.cat([state, pad], dim=1)
            else:
                state = state[:, : self.state_dim]

        features = self.feature_extractor(state)
        
        agent_logits = self.agent_head(features)
        depth_logit = self.depth_head(features)
        time_budgets_logits = self.time_budget_head(features)
        early_exit_logit = self.early_exit_head(features)
        memory_fetch_logit = self.memory_fetch_head(features)
        require_council_logit = self.require_council_head(features)
        exploration_noise_logit = self.exploration_noise_head(features)
        
        return (
            agent_logits,
            depth_logit,
            time_budgets_logits,
            early_exit_logit,
            memory_fetch_logit,
            require_council_logit,
            exploration_noise_logit
        )
    
    def get_action_dim(self) -> int:
        """Get dimension of encoded action vector"""
        # This matches ActionEncoder.get_action_dim()
        return self.agent_vocab_size * 2 + 1 + 1 + 2 + 1


class SmartNNLoss(nn.Module):
    """Combined loss function for Smart NN training"""
    
    def __init__(self,
                 agent_loss_weight: float = 1.0,
                 depth_loss_weight: float = 0.5,
                 time_budget_loss_weight: float = 0.3,
                 early_exit_loss_weight: float = 0.2,
                 flag_loss_weight: float = 0.3,
                 exploration_loss_weight: float = 0.1):
        """
        Args:
            agent_loss_weight: Weight for agent selection loss
            depth_loss_weight: Weight for depth budget loss
            time_budget_loss_weight: Weight for time budget loss
            early_exit_loss_weight: Weight for early exit bias loss
            flag_loss_weight: Weight for boolean flag losses
            exploration_loss_weight: Weight for exploration noise loss
        """
        super().__init__()
        self.agent_loss_weight = agent_loss_weight
        self.depth_loss_weight = depth_loss_weight
        self.time_budget_loss_weight = time_budget_loss_weight
        self.early_exit_loss_weight = early_exit_loss_weight
        self.flag_loss_weight = flag_loss_weight
        self.exploration_loss_weight = exploration_loss_weight
        
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self,
                outputs: Tuple[torch.Tensor, ...],
                targets: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss
        
        Args:
            outputs: Tuple of model outputs
            targets: Target action vector [batch_size, action_dim]
            
        Returns:
            (total_loss, loss_dict) where loss_dict contains per-component losses
        """
        agent_logits, depth_logit, time_budgets_logits, early_exit_logit, \
            memory_fetch_logit, require_council_logit, exploration_noise_logit = outputs
        
        batch_size = targets.size(0)
        agent_vocab_size = agent_logits.size(1)
        
        # Split targets
        idx = 0
        agent_targets = targets[:, idx:idx+agent_vocab_size]
        idx += agent_vocab_size
        
        depth_target = targets[:, idx:idx+1]
        idx += 1
        
        time_budgets_targets = targets[:, idx:idx+agent_vocab_size]
        idx += agent_vocab_size
        
        early_exit_target = targets[:, idx:idx+1]
        idx += 1
        
        memory_fetch_target = targets[:, idx:idx+1]
        idx += 1
        
        require_council_target = targets[:, idx:idx+1]
        idx += 1
        
        exploration_noise_target = targets[:, idx:idx+1]
        idx += 1
        
        # Compute losses
        agent_loss = self.bce_loss(agent_logits, agent_targets) * self.agent_loss_weight
        depth_loss = self.mse_loss(depth_logit, depth_target) * self.depth_loss_weight
        time_budget_loss = self.mse_loss(time_budgets_logits, time_budgets_targets) * self.time_budget_loss_weight
        early_exit_loss = self.mse_loss(early_exit_logit, early_exit_target) * self.early_exit_loss_weight
        memory_fetch_loss = self.bce_loss(memory_fetch_logit, memory_fetch_target) * self.flag_loss_weight
        require_council_loss = self.bce_loss(require_council_logit, require_council_target) * self.flag_loss_weight
        exploration_loss = self.mse_loss(exploration_noise_logit, exploration_noise_target) * self.exploration_loss_weight
        
        total_loss = (
            agent_loss + depth_loss + time_budget_loss + early_exit_loss +
            memory_fetch_loss + require_council_loss + exploration_loss
        )
        
        loss_dict = {
            "total": total_loss.item(),
            "agent": agent_loss.item(),
            "depth": depth_loss.item(),
            "time_budget": time_budget_loss.item(),
            "early_exit": early_exit_loss.item(),
            "memory_fetch": memory_fetch_loss.item(),
            "require_council": require_council_loss.item(),
            "exploration": exploration_loss.item()
        }
        
        return total_loss, loss_dict


def save_model(model: SmartNNModel, agent_vocab: list, state_dim: int, path: str):
    """Save model with metadata"""
    import torch
    torch.save({
        "model_state_dict": model.state_dict(),
        "agent_vocab": agent_vocab,
        "state_dim": state_dim,
        "model_config": {
            "hidden_dim": model.hidden_dim,
            "output_dim": model.output_dim,
            "agent_vocab_size": model.agent_vocab_size
        }
    }, path)


def load_model(path: str, device: Optional[str] = None):
    """Load model with metadata"""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    checkpoint = torch.load(path, map_location=device)
    
    agent_vocab = checkpoint["agent_vocab"]
    state_dim = checkpoint["state_dim"]
    model_config = checkpoint["model_config"]
    
    model = SmartNNModel(
        state_dim=state_dim,
        agent_vocab_size=len(agent_vocab),
        hidden_dim=model_config["hidden_dim"],
        output_dim=model_config["output_dim"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, agent_vocab, state_dim

