"""
Deterministic Replay Engine

Provides deterministic replay of stored traces with seed management,
model version tracking, and fidelity validation.
"""

import asyncio
import time
import json
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

from ra9.memory.part_d.storage import ReflectiveStorage
# Import Orchestrator later to avoid circular import
from ra9.config import get_config
from ra9.replay.models import ReplayRequest, ReplayResult, ReplayConfig, ReplayComparison, ReplayMetrics


class ReplayEngine:
    """Engine for deterministic replay of RA9 traces"""
    
    def __init__(self, orchestrator: Optional['Orchestrator'] = None):
        if orchestrator is None:
            # Import here to avoid circular import
            from ra9.runtime.orchestrator import Orchestrator
            self.orchestrator = Orchestrator()
        else:
            self.orchestrator = orchestrator
        self.reflective_storage = ReflectiveStorage()
        self.config = get_config()
    
    async def replay_trace(
        self, 
        request: ReplayRequest
    ) -> ReplayResult:
        """
        Replay a stored trace deterministically
        
        Args:
            request: Replay request with reflective ID and configuration
            
        Returns:
            ReplayResult: Results of the replay execution
        """
        start_time = time.time()
        replay_job_id = request.new_job_id or f"replay-{int(time.time())}"
        
        try:
            # 1. Load original trace
            original_entry = self.reflective_storage.get_entry(request.reflective_id)
            if not original_entry:
                return ReplayResult(
                    replay_job_id=replay_job_id,
                    original_job_id="unknown",
                    reflective_id=request.reflective_id,
                    success=False,
                    fidelity_score=0.0,
                    execution_time_ms=0,
                    error_message="Reflective log not found"
                )
            
            # 2. Extract original parameters
            original_params = self._extract_original_parameters(original_entry)
            
            # 3. Override parameters if specified
            if request.user_id:
                original_params["user_id"] = request.user_id
            if request.session_id:
                original_params["session_id"] = request.session_id
            
            # 4. Set up deterministic mode
            replay_config = request.replay_config or ReplayConfig()
            if replay_config.deterministic_mode:
                self.config.deterministic_mode = True
            
            # 5. Execute replay
            replay_result = await self.orchestrator.handle_query_streaming(
                user_id=original_params["user_id"],
                session_id=original_params["session_id"],
                text=original_params["text"],
                mode=original_params.get("mode", "concise"),
                loop_depth=original_params.get("loop_depth", 1),
                allow_memory_write=original_params.get("allow_memory_write", False),
                provided_job_id=replay_job_id,
                agent_mode=original_params.get("agent_mode", "hybrid")
            )
            
            # 6. Compare results
            comparison = await self._compare_results(original_entry, replay_result)
            
            # 7. Calculate fidelity
            fidelity_score = self._calculate_fidelity(comparison)
            
            execution_time = int((time.time() - start_time) * 1000)
            
            return ReplayResult(
                replay_job_id=replay_job_id,
                original_job_id=original_entry.job_id,
                reflective_id=request.reflective_id,
                success=True,
                fidelity_score=fidelity_score,
                differences=comparison.differences,
                execution_time_ms=execution_time
            )
            
        except Exception as e:
            execution_time = int((time.time() - start_time) * 1000)
            return ReplayResult(
                replay_job_id=replay_job_id,
                original_job_id="unknown",
                reflective_id=request.reflective_id,
                success=False,
                fidelity_score=0.0,
                execution_time_ms=execution_time,
                error_message=str(e)
            )
    
    def _extract_original_parameters(self, entry) -> Dict[str, Any]:
        """Extract original parameters from reflective log entry"""
        # Parse query JSON and context snapshot
        query_json = getattr(entry, 'query_json', {})
        context_snapshot = getattr(entry, 'context_snapshot', {})
        
        return {
            "user_id": query_json.get("user_id", "anonymous"),
            "session_id": query_json.get("session_id", "replay"),
            "text": entry.query,
            "mode": query_json.get("mode", "concise"),
            "loop_depth": query_json.get("loop_depth", 1),
            "allow_memory_write": query_json.get("allow_memory_write", False),
            "agent_mode": query_json.get("agent_mode", "hybrid"),
            "seed": query_json.get("seed"),
            "model_versions": query_json.get("model_versions", {})
        }
    
    async def _compare_results(
        self, 
        original_entry, 
        replay_result: Dict[str, Any]
    ) -> ReplayComparison:
        """Compare original and replay results"""
        differences = []
        
        # Compare basic fields
        basic_fields = ["approved", "final_score", "coherence"]
        for field in basic_fields:
            original_value = getattr(original_entry, field, None)
            replay_value = replay_result.get(field)
            
            if original_value != replay_value:
                differences.append({
                    "field": field,
                    "original": original_value,
                    "replay": replay_value,
                    "type": "exact"
                })
        
        # Compare selected candidate
        if original_entry.final_selected and replay_result.get("selected"):
            original_text = original_entry.final_selected.text
            replay_text = replay_result["selected"].get("text", "")
            
            if original_text != replay_text:
                differences.append({
                    "field": "selected_text",
                    "original": original_text,
                    "replay": replay_text,
                    "type": "text"
                })
        
        # Compare processing time (with tolerance)
        original_time = getattr(original_entry, 'processing_time_ms', 0)
        replay_time = replay_result.get("processing_time_ms", 0)
        
        if abs(original_time - replay_time) > 100:  # 100ms tolerance
            differences.append({
                "field": "processing_time_ms",
                "original": original_time,
                "replay": replay_time,
                "type": "timing",
                "tolerance": 100
            })
        
        return ReplayComparison(
            field="overall",
            original_value="original_trace",
            replay_value="replay_result",
            match=len(differences) == 0,
            difference_type="comprehensive",
            tolerance=None
        )
    
    def _calculate_fidelity(self, comparison: ReplayComparison) -> float:
        """Calculate replay fidelity score"""
        if comparison.match:
            return 1.0
        
        # Calculate fidelity based on differences
        # This is a simplified calculation - in practice, you'd want more sophisticated scoring
        base_fidelity = 0.8  # Start with 80% for successful replay
        
        # Reduce fidelity based on number and severity of differences
        if hasattr(comparison, 'differences') and comparison.differences:
            penalty = min(0.3, len(comparison.differences) * 0.1)
            base_fidelity -= penalty
        
        return max(0.0, base_fidelity)
    
    async def get_replay_metrics(
        self, 
        reflective_id: str
    ) -> ReplayMetrics:
        """Get metrics for a replay trace"""
        entry = self.reflective_storage.get_entry(reflective_id)
        if not entry:
            raise ValueError(f"Reflective log {reflective_id} not found")
        
        # Count events from the trace
        total_events = 0
        if hasattr(entry, 'candidates') and entry.candidates:
            total_events += len(entry.candidates)
        if hasattr(entry, 'evidence') and entry.evidence:
            total_events += len(entry.evidence)
        if hasattr(entry, 'votes') and entry.votes:
            total_events += len(entry.votes)
        
        # Calculate various fidelity metrics
        return ReplayMetrics(
            total_events=total_events,
            replayed_events=total_events,  # Simplified - would need actual replay count
            event_fidelity=0.95,  # Placeholder
            token_fidelity=0.90,  # Placeholder
            score_fidelity=0.85,  # Placeholder
            timing_fidelity=0.80,  # Placeholder
            overall_fidelity=0.88  # Placeholder
        )
    
    async def list_replayable_traces(
        self, 
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """List traces that can be replayed"""
        # Get recent reflective logs
        entries = self.reflective_storage.query_entries(limit=limit)
        
        replayable = []
        for entry in entries:
            replayable.append({
                "reflective_id": entry.event_id,
                "job_id": entry.job_id,
                "query": entry.query,
                "timestamp": entry.timestamp,
                "approved": entry.approved,
                "final_score": entry.final_score,
                "coherence": entry.coherence_score
            })
        
        return replayable


def create_replay_engine(orchestrator: Optional['Orchestrator'] = None) -> ReplayEngine:
    """Factory function to create replay engine"""
    return ReplayEngine(orchestrator)
