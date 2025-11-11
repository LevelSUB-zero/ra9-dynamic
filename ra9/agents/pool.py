"""
Agent pool & router. Produces AgentOutput objects from selected workers.

Supports both stub workers (for testing) and real Ollama workers (for production).
"""

from typing import Any, Dict, List, Tuple, Optional
import random
import asyncio

from ra9.memory.part_d.models import AgentOutput
from ra9.llm.adapter import create_llm_adapter
# Removed separate Gemini adapter - using unified LLMAdapter
from ra9.config import get_config
# Import workers conditionally to avoid circular imports


class BaseWorker:
    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id

    def run(self, job_id: str, user_id: str, text: str, context: Dict[str, Any]) -> AgentOutput:
        raise NotImplementedError


class LogicWorker(BaseWorker):
    def run(self, job_id: str, user_id: str, text: str, context: Dict[str, Any]) -> AgentOutput:
        # Use context hits to produce a grounded answer
        internal_hits = context.get("_internal_hits", [])
        prov = {}
        for i, h in enumerate(internal_hits):
            prov[f"memory_{i}"] = {
                "type": "memory",
                "id": h["id"],
                "score": h["score"],
                "content": h.get("content"),
                "signer_id": "memory_manager",
                "evidence_type": None,
                "source": "memory"
            }
        
        # Generate meaningful response text (not empty)
        if internal_hits:
            response_text = f"I found {len(internal_hits)} relevant memory item(s). Based on the context: {text}. The memories suggest this is a logical query that requires careful reasoning."
        else:
            response_text = f"Logical analysis of: {text}. This appears to be a query that requires structured reasoning. Without additional context, I'll provide a logical framework for addressing this."
        
        return AgentOutput(
            candidate_id=f"{self.agent_id}_c1",
            job_id=job_id,
            agent_id=self.agent_id,
            text=response_text,
            agent_confidence=0.8,
            provenance=prov,
            reasoning_trace="logic_worker_stub",
            speculative=False,
            claims=[],
        )


class CreativeWorker(BaseWorker):
    def run(self, job_id: str, user_id: str, text: str, context: Dict[str, Any]) -> AgentOutput:
        rnd = random.Random(42)
        
        # Generate meaningful response text (not empty)
        response_text = f"Creative perspective on: {text}. This query invites imaginative thinking and creative problem-solving approaches. Let me explore this from multiple angles."
        
        return AgentOutput(
            candidate_id=f"{self.agent_id}_c1",
            job_id=job_id,
            agent_id=self.agent_id,
            text=response_text,
            agent_confidence=0.6 + rnd.random() * 0.2,
            provenance={},
            reasoning_trace="creative_worker_stub",
            speculative=True,
            claims=[],
        )


class AgentRouter:
    def __init__(self, event_bus=None):
        self.event_bus = event_bus
        self.config = get_config()
        self._llm_adapter = None
    
    def _get_llm_adapter(self):
        """Lazy load LLM adapter"""
        if self._llm_adapter is None:
            self._llm_adapter = create_llm_adapter()
        return self._llm_adapter
    
    def select_agents(
        self, 
        text: str, 
        mode: str, 
        agent_mode: str = "hybrid",
        ollama_host: Optional[str] = None,
        ollama_model: Optional[str] = None
    ) -> Tuple[List[BaseWorker], Dict[str, Dict[str, float]]]:
        """
        Select agents based on mode and configuration (BASELINE ROUTER - FALLBACK ONLY)
        
        NOTE: This router is used as a fallback only when SmartNN is disabled or fails.
        When SmartNN is enabled and provides a plan, agents are created directly via
        agent_factory.create_agents_from_smartnn_plan() without calling this method.
        
        Args:
            text: Input text query
            mode: Processing mode (concise, detailed, etc.)
            agent_mode: Agent selection mode (real|stub|hybrid)
            
        Returns:
            Tuple of (workers, cwm_weights)
        """
        workers: List[BaseWorker] = []
        
        if agent_mode == "stub":
            # Use only stub workers
            workers = [LogicWorker("logic_v1"), CreativeWorker("creative_v1")]
        elif agent_mode == "real":
            # Use unified LLM adapter (supports both Ollama and Gemini)
            try:
                from ra9.agents.ollama_worker import OllamaWorker
                # Create LLM adapter with custom settings if provided
                if ollama_host or ollama_model:
                    from ra9.config import RA9Config
                    # Create a new config instance with custom settings
                    config = RA9Config()
                    if ollama_host:
                        config.ollama_host = ollama_host
                    if ollama_model:
                        config.ollama_model = ollama_model
                    from ra9.llm.adapter import LLMAdapter
                    llm_adapter = LLMAdapter(config)
                else:
                    llm_adapter = self._get_llm_adapter()
                workers = [
                    OllamaWorker("logic_v1", llm_adapter, self.event_bus),
                    OllamaWorker("creative_v1", llm_adapter, self.event_bus)
                ]
            except Exception as e:
                # Fallback to stubs if LLM unavailable
                print(f"Warning: LLM unavailable, falling back to stubs: {e}")
                workers = [LogicWorker("logic_v1"), CreativeWorker("creative_v1")]
        else:  # hybrid mode
            # Mix of real and stub workers
            try:
                from ra9.agents.ollama_worker import OllamaWorker
                # Create LLM adapter with custom Ollama settings if provided
                if ollama_host or ollama_model:
                    from ra9.config import RA9Config
                    # Create a new config instance with custom settings
                    config = RA9Config()
                    if ollama_host:
                        config.ollama_host = ollama_host
                    if ollama_model:
                        config.ollama_model = ollama_model
                    from ra9.llm.adapter import LLMAdapter
                    llm_adapter = LLMAdapter(config)
                else:
                    llm_adapter = self._get_llm_adapter()
                workers = [
                    OllamaWorker("logic_v1", llm_adapter, self.event_bus),
                    CreativeWorker("creative_v1")  # Keep creative as stub for now
                ]
            except Exception as e:
                print(f"Warning: Ollama unavailable in hybrid mode, using stubs: {e}")
                workers = [LogicWorker("logic_v1"), CreativeWorker("creative_v1")]
        
        # Calculate CWM weights - structure expected by aggregator
        # Aggregator expects: {"agent_weights": {council_agent_id: weight}, "axis_weights": {axis: weight}}
        # For baseline router, we don't have council agent IDs, so use default structure
        cwm = {
            "agent_weights": {},  # Will use defaults (1.0) if empty
            "axis_weights": {}    # Will use defaults if empty
        }
        
        return workers, cwm


