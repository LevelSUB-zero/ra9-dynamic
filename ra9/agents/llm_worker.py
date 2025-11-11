from typing import Dict, Any, Optional

from ra9.agents.pool import BaseWorker
from ra9.memory.part_d.models import AgentOutput


class LLMWorker(BaseWorker):
    """Provider-agnostic worker using the unified LLM adapter (e.g., Gemini)."""

    def __init__(self, agent_id: str, llm_adapter, event_bus=None):
        super().__init__(agent_id)
        self.llm_adapter = llm_adapter
        self.event_bus = event_bus

    async def run_streaming(
        self,
        job_id: str,
        user_id: str,
        text: str,
        context: Dict[str, Any]
    ) -> AgentOutput:
        response_text = ""
        model = getattr(getattr(self.llm_adapter, "config", None), "gemini_model", "gemini-2.0-flash")

        try:
            async for token in self.llm_adapter.generate_stream(
                prompt=self._build_prompt(text, context),
                model=model,
                params={}
            ):
                if token:
                    response_text += token
        except Exception as e:
            if self.event_bus:
                await self.event_bus.publish(
                    "agent.error",
                    job_id,
                    {"agent_id": self.agent_id, "error": str(e), "partial_response": response_text}
                )
            if not response_text:
                response_text = f"I encountered an error while processing your query: {str(e)}."

        # Ensure non-empty output
        if not response_text or not response_text.strip():
            response_text = f"Based on the query '{text}', I will provide a helpful response shortly."

        return AgentOutput(
            candidate_id=f"{self.agent_id}_c1",
            job_id=job_id,
            agent_id=self.agent_id,
            text=response_text,
            agent_confidence=0.8,
            provenance={},
            reasoning_trace=f"{self.agent_id}_llm_worker",
            speculative=False,
            claims=[],
        )

    def _build_prompt(self, text: str, context: Dict[str, Any]) -> str:
        # Simple prompt that uses context hits if present
        internal_hits = context.get("_internal_hits", [])
        if internal_hits:
            return (
                "Use the following context to answer the user succinctly.\n\n" +
                "Context:\n" +
                "\n".join([str(h.get("content", "")) for h in internal_hits]) +
                f"\n\nUser: {text}\nAssistant:"
            )
        return f"User: {text}\nAssistant:"


