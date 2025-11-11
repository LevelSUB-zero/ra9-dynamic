"""
Agent Factory Module

Creates agent instances directly from SmartNN plans without calling the baseline router.
This ensures SmartNN is the primary routing system with clean separation from baseline logic.
"""

from typing import List, Dict, Any, Optional, Tuple
from ra9.agents.pool import BaseWorker, LogicWorker, CreativeWorker
from ra9.llm.adapter import create_llm_adapter
from ra9.config import RA9Config


def create_agents_from_smartnn_plan(
    smartnn_action: Any,
    agent_mode: str = "hybrid",
    ollama_host: Optional[str] = None,
    ollama_model: Optional[str] = None,
    event_bus: Optional[Any] = None
) -> Tuple[List[BaseWorker], Dict[str, Dict[str, float]]]:
    """
    Create agent workers directly from SmartNN plan without calling baseline router.
    
    Supports both Gemini (via LLM adapter) and stub workers based on agent_mode.
    
    Args:
        smartnn_action: SmartNN Action object with agent_list, depth_budget, time_budgets, etc.
        agent_mode: Agent mode ("real" | "stub" | "hybrid") - "real" uses Gemini/Ollama via LLM adapter
        ollama_host: Optional custom Ollama host (for Ollama provider only)
        ollama_model: Optional custom Ollama model (for Ollama provider only)
        event_bus: Optional event bus for agent events
        
    Returns:
        Tuple of (workers list, cwm_weights dict)
    """
    workers: List[BaseWorker] = []
    agent_list = smartnn_action.agent_list if hasattr(smartnn_action, 'agent_list') else []
    
    if agent_mode == "stub":
        # Use only stub workers
        for agent_id in agent_list:
            if agent_id == "logic_v1":
                workers.append(LogicWorker("logic_v1"))
            elif agent_id == "creative_v1":
                workers.append(CreativeWorker("creative_v1"))
            elif agent_id == "emotion_v1":
                workers.append(CreativeWorker("emotion_v1"))  # Using CreativeWorker as stub for now
            elif agent_id == "strategy_v1":
                workers.append(LogicWorker("strategy_v1"))  # Using LogicWorker as stub for now
    
    elif agent_mode == "real":
        # Use real LLM workers (Gemini via unified LLM adapter)
        try:
            from ra9.agents.llm_worker import LLMWorker
            
            # Create LLM adapter (works for both Gemini and Ollama)
            if ollama_host or ollama_model:
                config = RA9Config()
                if ollama_host:
                    config.ollama_host = ollama_host
                if ollama_model:
                    config.ollama_model = ollama_model
                from ra9.llm.adapter import LLMAdapter
                llm_adapter = LLMAdapter(config)
            else:
                llm_adapter = create_llm_adapter()  # Uses config (Gemini or Ollama)
            
            for agent_id in agent_list:
                workers.append(LLMWorker(agent_id, llm_adapter, event_bus))
        
        except Exception as e:
            # Fallback to stubs if LLM unavailable
            print(f"Warning: LLM unavailable, falling back to stubs: {e}")
            for agent_id in agent_list:
                if agent_id == "logic_v1":
                    workers.append(LogicWorker("logic_v1"))
                elif agent_id == "creative_v1":
                    workers.append(CreativeWorker("creative_v1"))
                else:
                    workers.append(LogicWorker(agent_id))
    
    else:  # hybrid mode
        # Mix of real and stub workers
        try:
            from ra9.agents.llm_worker import LLMWorker
            
            # Create LLM adapter
            if ollama_host or ollama_model:
                config = RA9Config()
                if ollama_host:
                    config.ollama_host = ollama_host
                if ollama_model:
                    config.ollama_model = ollama_model
                from ra9.llm.adapter import LLMAdapter
                llm_adapter = LLMAdapter(config)
            else:
                llm_adapter = create_llm_adapter()
            
            for agent_id in agent_list:
                if agent_id == "creative_v1":
                    # Keep creative as stub in hybrid mode for now
                    workers.append(CreativeWorker("creative_v1"))
                else:
                    workers.append(LLMWorker(agent_id, llm_adapter, event_bus))
        
        except Exception as e:
            print(f"Warning: LLM unavailable in hybrid mode, using stubs: {e}")
            for agent_id in agent_list:
                if agent_id == "logic_v1":
                    workers.append(LogicWorker("logic_v1"))
                elif agent_id == "creative_v1":
                    workers.append(CreativeWorker("creative_v1"))
                else:
                    workers.append(LogicWorker(agent_id))
    
    # Calculate CWM weights - structure expected by aggregator
    # Aggregator expects: {"agent_weights": {agent_id: weight}, "axis_weights": {axis: weight}}
    cwm_weights = {
        "agent_weights": {agent_id: 1.0 for agent_id in agent_list},
        "axis_weights": {}  # Will use defaults if empty
    }
    
    return workers, cwm_weights

