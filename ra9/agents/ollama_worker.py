"""
Ollama Worker Implementation

Real LLM worker that calls Ollama models with streaming support and event bus integration.
"""

import asyncio
import time
from typing import Dict, Any, List, Optional
from jinja2 import Template

from ra9.memory.part_d.models import AgentOutput
from ra9.agents.pool import BaseWorker
from ra9.llm.adapter import LLMAdapter
from ra9.config import get_config


class OllamaWorker(BaseWorker):
    """Worker that uses real Ollama LLM with streaming support"""
    
    def __init__(
        self, 
        agent_id: str, 
        llm_adapter: LLMAdapter, 
        event_bus=None,
        prompt_template: Optional[str] = None
    ):
        super().__init__(agent_id)
        self.llm = llm_adapter
        self.event_bus = event_bus
        self.config = get_config()
        
        # Load prompt template
        self.prompt_template = prompt_template or self._get_default_template()
        self.template = Template(self.prompt_template)
    
    def _get_default_template(self) -> str:
        """Get default prompt template based on agent type"""
        if "logic" in self.agent_id.lower():
            return """You are a logical reasoning agent. Analyze the following query and provide a well-reasoned response.

Query: {{ text }}

Context:
{% for hit in context.get('_internal_hits', []) %}
- {{ hit.get('content', '') }} (score: {{ hit.get('score', 0) }})
{% endfor %}

Provide a clear, logical response based on the available context. If you reference specific information, cite the source."""
        
        elif "creative" in self.agent_id.lower():
            return """You are a creative agent. Respond to the following query with creativity and imagination while being helpful.

Query: {{ text }}

Context:
{% for hit in context.get('_internal_hits', []) %}
- {{ hit.get('content', '') }} (score: {{ hit.get('score', 0) }})
{% endfor %}

Provide a creative and engaging response. Be imaginative but stay grounded in the available context."""
        
        else:
            return """You are an AI assistant. Respond to the following query helpfully and accurately.

Query: {{ text }}

Context:
{% for hit in context.get('_internal_hits', []) %}
- {{ hit.get('content', '') }} (score: {{ hit.get('score', 0) }})
{% endfor %}

Provide a helpful response based on the available context."""
    
    async def run_streaming(
        self,
        job_id: str,
        user_id: str,
        text: str,
        context: Dict[str, Any]
    ) -> AgentOutput:
        """
        Run agent with token streaming to event bus
        
        Args:
            job_id: Unique job identifier
            user_id: User identifier
            text: Input text query
            context: Context including memory hits
            
        Returns:
            AgentOutput: Agent response with provenance
        """
        start_time = time.time()
        
        # Build prompt from template
        prompt = self.template.render(text=text, context=context)
        
        # Publish agent started event
        if self.event_bus:
            await self.event_bus.publish(
                "agent.started",
                job_id,
                {
                    "agent_id": self.agent_id,
                    "prompt_length": len(prompt),
                    "context_hits": len(context.get('_internal_hits', []))
                }
            )
        
        # Generate response with streaming
        response_text = ""
        token_count = 0
        
        try:
            # Use correct model based on provider
            model = self.config.gemini_model if self.config.llm_provider == "gemini" else self.config.ollama_model
            
            async for token in self.llm.generate_stream(
                prompt=prompt,
                model=model,
                params={"temperature": 0.0 if self.config.deterministic_mode else 0.7},
                seed=context.get('seed')
            ):
                response_text += token
                token_count += 1
                
                # Publish token event
                if self.event_bus:
                    await self.event_bus.publish(
                        "agent.token",
                        job_id,
                        {
                            "agent_id": self.agent_id,
                            "token": token,
                            "position": token_count,
                            "partial_response": response_text
                        }
                    )
        
        except Exception as e:
            # Publish error event
            if self.event_bus:
                await self.event_bus.publish(
                    "agent.error",
                    job_id,
                    {
                        "agent_id": self.agent_id,
                        "error": str(e),
                        "partial_response": response_text
                    }
                )
            # If we have partial response, use it; otherwise generate fallback
            if not response_text:
                response_text = f"I encountered an error while processing your query: {str(e)}. Please try rephrasing your question."
        
        # If response is still empty after streaming, generate a fallback
        if not response_text or not response_text.strip():
            response_text = f"Based on the query '{text}', I need to provide a thoughtful response. However, I encountered difficulties generating a complete answer. Please try rephrasing your question."
        
        # Calculate confidence based on response characteristics
        confidence = self._calculate_confidence(response_text, context)
        
        # Extract claims (simplified)
        claims = self._extract_claims(response_text)
        
        # Build provenance from context hits
        provenance = self._build_provenance(context)
        
        processing_time = time.time() - start_time
        
        # Publish agent finished event
        if self.event_bus:
            await self.event_bus.publish(
                "agent.finished",
                job_id,
                {
                    "agent_id": self.agent_id,
                    "response_length": len(response_text),
                    "token_count": token_count,
                    "confidence": confidence,
                    "processing_time": processing_time,
                    "claims_count": len(claims)
                }
            )
        
        return AgentOutput(
            candidate_id=f"{self.agent_id}_c1",
            job_id=job_id,
            agent_id=self.agent_id,
            text=response_text,
            agent_confidence=confidence,
            provenance=provenance,
            reasoning_trace=f"ollama_worker_{self.agent_id}",
            speculative=False,
            claims=claims
        )
    
    def run(self, job_id: str, user_id: str, text: str, context: Dict[str, Any]) -> AgentOutput:
        """
        Synchronous wrapper for run_streaming
        
        This method is required by BaseWorker interface but delegates to async version
        """
        # Run async method in new event loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(
                self.run_streaming(job_id, user_id, text, context)
            )
        finally:
            loop.close()
    
    def _calculate_confidence(self, response: str, context: Dict[str, Any]) -> float:
        """Calculate confidence score based on response characteristics"""
        base_confidence = 0.7
        
        # Adjust based on response length
        if len(response) < 10:
            base_confidence -= 0.2
        elif len(response) > 200:
            base_confidence += 0.1
        
        # Adjust based on context hits
        context_hits = len(context.get('_internal_hits', []))
        if context_hits > 0:
            base_confidence += min(0.2, context_hits * 0.05)
        
        # Adjust based on response quality indicators
        if "I don't know" in response.lower() or "I'm not sure" in response.lower():
            base_confidence -= 0.1
        
        if any(word in response.lower() for word in ["definitely", "certainly", "clearly"]):
            base_confidence += 0.1
        
        return max(0.1, min(1.0, base_confidence))
    
    def _extract_claims(self, text: str) -> List[Dict[str, Any]]:
        """Extract claims from response text (simplified implementation)"""
        from ra9.memory.part_d.models import Claim
        
        claims = []
        
        # Simple claim extraction based on sentence structure
        sentences = text.split('. ')
        for i, sentence in enumerate(sentences):
            if len(sentence.strip()) > 10:  # Filter out very short sentences
                # Create a proper Claim object
                claim = Claim(
                    text=sentence.strip(),
                    subject="unknown",  # Simplified for now
                    predicate="states",
                    object=sentence.strip(),
                    canonical_form=sentence.strip().lower(),
                    confidence=0.8
                )
                claims.append(claim)
        
        return claims[:5]  # Limit to 5 claims
    
    def _build_provenance(self, context: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Build provenance from context memory hits"""
        provenance = {}
        
        for i, hit in enumerate(context.get('_internal_hits', [])):
            provenance[f"memory_{i}"] = {
                "type": "memory",
                "id": hit.get("id", f"hit_{i}"),
                "score": hit.get("score", 0.0),
                "content": hit.get("content", ""),
                "signer_id": "memory_manager",
                "evidence_type": None,
                "source": "memory"
            }
        
        return provenance
