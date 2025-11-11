"""
Safety Guardrails for Smart NN Actions

Validates and potentially blocks unsafe actions recommended by the policy.
"""

from typing import Tuple, Dict, Any

from ra9.config import get_config
from .action_schema import Action


class SafetyGuard:
    """Validates Smart NN actions for safety constraints"""
    
    def __init__(self):
        self.config = get_config()
        self.strict_mode = self.config.smartnn_safety_strict_mode
        
        # Hard limits
        self.max_depth = 5
        self.max_time_budget_per_agent_ms = 30000  # 30 seconds
        self.max_total_agents = 10
    
    def validate_action(self, action: Action, context: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate action for safety constraints
        
        Args:
            action: Action to validate
            context: Context dict with user_id, allow_memory_write, etc.
            
        Returns:
            (is_valid, reason) tuple
        """
        # Check depth budget
        if action.depth_budget > self.max_depth:
            return False, f"Depth budget {action.depth_budget} exceeds maximum {self.max_depth}"
        
        # Check number of agents
        if len(action.agent_list) > self.max_total_agents:
            return False, f"Number of agents {len(action.agent_list)} exceeds maximum {self.max_total_agents}"
        
        # Check time budgets
        for agent_id, time_ms in action.time_budgets.items():
            if time_ms > self.max_time_budget_per_agent_ms:
                return False, f"Time budget {time_ms}ms for {agent_id} exceeds maximum {self.max_time_budget_per_agent_ms}ms"
        
        # Check memory write consent
        if action.do_memory_fetch and not context.get("allow_memory_write", False):
            # Memory fetch is usually okay, but we check context
            pass  # This is informational, not blocking
        
        # Check tool permit requirements
        # In strict mode, require explicit consent for tool usage
        if self.strict_mode:
            # Additional checks can be added here
            pass
        
        return True, "Action validated"
    
    def sanitize_action(self, action: Action, context: Dict[str, Any]) -> Action:
        """
        Sanitize action by clamping unsafe values
        
        Args:
            action: Action to sanitize
            context: Context dict
            
        Returns:
            Sanitized action
        """
        # Clamp depth
        depth_budget = min(action.depth_budget, self.max_depth)
        
        # Limit number of agents
        agent_list = action.agent_list[:self.max_total_agents]
        
        # Clamp time budgets
        sanitized_time_budgets = {}
        for agent_id, time_ms in action.time_budgets.items():
            sanitized_time_budgets[agent_id] = min(time_ms, self.max_time_budget_per_agent_ms)
        
        # Respect memory write consent
        do_memory_fetch = action.do_memory_fetch
        if not context.get("allow_memory_write", False):
            # Can still fetch for reading, but respect write consent
            pass
        
        return Action(
            agent_list=agent_list,
            depth_budget=depth_budget,
            time_budgets=sanitized_time_budgets,
            early_exit_threshold_bias=action.early_exit_threshold_bias,
            do_memory_fetch=do_memory_fetch,
            require_council=action.require_council,
            exploration_noise=action.exploration_noise
        )

