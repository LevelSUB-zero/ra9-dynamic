"""
Smart NN Controller - Integration point for learned routing

Loads trained model and provides planning interface for orchestrator.
"""

import torch
import random
from typing import Dict, Any, Optional
from pathlib import Path

from ra9.config import get_config
from .state_encoder import StateEncoder
from .action_schema import Action, ActionDecoder
from .model import load_model
import os


class SmartNNController:
    """Smart NN Meta-Controller for learned routing decisions"""
    
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        """
        Args:
            model_path: Path to trained model file (or None to use config)
            device: Device to run on ('cpu' or 'cuda')
        """
        self.config = get_config()
        
        # Load model
        model_path = model_path or self.config.smartnn_model_path
        if not model_path or not Path(model_path).exists():
            raise ValueError(f"Model not found at {model_path}. Train a model first or set SMARTNN_MODEL_PATH.")
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.agent_vocab, self.state_dim = load_model(model_path, self.device)
        
        # Initialize encoders/decoders
        self.state_encoder = StateEncoder()
        self.action_decoder = ActionDecoder(
            agent_vocab=self.agent_vocab,
            max_depth=5,
            max_time_budget=10000,
            agent_selection_threshold=float(os.getenv("SMARTNN_AGENT_THRESH", "0.5")),
            top2_min_prob=float(os.getenv("SMARTNN_TOP2_MIN_PROB", "0.60")),
            top2_gap=float(os.getenv("SMARTNN_TOP2_GAP", "0.10")),
            max_selected_agents=int(os.getenv("SMARTNN_MAX_AGENTS", "2"))
        )
        
        # Canary mode
        self.canary_percentage = self.config.smartnn_canary_percentage
    
    def plan(self, state: Dict[str, Any]) -> Optional[Action]:
        """
        Generate action plan from state
        
        Args:
            state: State dictionary with query, context, mode, etc.
            
        Returns:
            Action object or None if should use baseline
        """
        # Canary mode: randomly decide whether to use Smart NN
        if self.canary_percentage < 1.0:
            if random.random() > self.canary_percentage:
                return None  # Use baseline router
        
        # Encode state
        state_vector = self.state_encoder.encode(
            query=state.get("query", ""),
            context=state.get("context", {}),
            mode=state.get("mode", "concise"),
            user_id=state.get("user_id"),
            previous_coherence=state.get("previous_coherence"),
            previous_repair_count=state.get("previous_repair_count"),
            system_load=state.get("system_load"),
            safety_flags=state.get("safety_flags")
        )
        
        # Predict action (pad/truncate to model's expected state_dim for backward-compat)
        import numpy as np
        vec = np.asarray(state_vector, dtype=np.float32)
        if vec.shape[0] < self.state_dim:
            pad = np.zeros(self.state_dim - vec.shape[0], dtype=np.float32)
            vec = np.concatenate([vec, pad], axis=0)
        elif vec.shape[0] > self.state_dim:
            vec = vec[: self.state_dim]

        state_tensor = torch.FloatTensor(vec).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(state_tensor)
            
            # Concatenate outputs for decoder
            agent_logits, depth_logit, time_budgets_logits, early_exit_logit, \
                memory_fetch_logit, require_council_logit, exploration_noise_logit = outputs
            
            # Build action vector (matches ActionEncoder format)
            action_vector_parts = [
                agent_logits.squeeze(0).cpu().numpy(),  # Agent logits
                depth_logit.squeeze(0).cpu().numpy(),   # Depth logit
                time_budgets_logits.squeeze(0).cpu().numpy(),  # Time budgets logits
                early_exit_logit.squeeze(0).cpu().numpy(),     # Early exit logit
                memory_fetch_logit.squeeze(0).cpu().numpy(),   # Memory fetch logit
                require_council_logit.squeeze(0).cpu().numpy(),  # Require council logit
                exploration_noise_logit.squeeze(0).cpu().numpy()  # Exploration noise logit
            ]
            
            action_vector = np.concatenate(action_vector_parts, axis=0)
        
        # Decode to Action
        action = self.action_decoder.decode(action_vector)
        
        return action
    
    def observe(self, job_outcome: Dict[str, Any]) -> None:
        """
        Observe job outcome for future training/learning
        
        Args:
            job_outcome: Dictionary with job results (reward, metrics, etc.)
        """
        # For Phase 1 (imitation learning), this is a no-op
        # In Phase 4, this would compute reward and store for online learning
        pass
    
    def is_enabled(self) -> bool:
        """Check if Smart NN is enabled"""
        return self.config.smartnn_enabled
    
    def get_model_version(self) -> Optional[str]:
        """Get Smart NN model version string"""
        # For now, use model path as version identifier
        # In production, would extract from model metadata
        if self.config.smartnn_model_path:
            return Path(self.config.smartnn_model_path).stem
        return None


def create_controller(model_path: Optional[str] = None) -> Optional[SmartNNController]:
    """Factory function to create Smart NN controller if enabled"""
    config = get_config()
    
    if not config.smartnn_enabled:
        return None
    
    try:
        return SmartNNController(model_path=model_path)
    except (ValueError, FileNotFoundError) as e:
        # Model not found or invalid - this is OK, system will use baseline router
        return None
    except Exception as e:
        # Other errors should be logged but not crash the system
        import logging
        logging.warning(f"Failed to initialize Smart NN controller: {e}")
        return None

