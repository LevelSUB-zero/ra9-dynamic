"""
Deterministic orchestrator wiring Parts A–D for a synchronous fast path.

Flow (MVP):
1) Build context snapshot via MemoryManager
2) Route & run agents in parallel (simplified stub pool)
3) Verify evidence, extract claims, align
4) Invoke Council (Part D) and aggregate
5) Finalize and return a JSON-serializable result

This is a scaffold consistent with the integration plan; internal modules
are minimal wrappers over existing Part D where possible.
"""

from typing import Any, Dict, List, Optional
import time
import uuid

from ra9.runtime.schemas import to_external_timestamp
from ra9.memory.manager import MemoryManager
# Import AgentRouter later to avoid circular import
from ra9.memory.part_d.council import Council
from ra9.memory.part_d.evidence import EvidenceVerifier
from ra9.memory.part_d.claim_extractor import ClaimExtractor
from ra9.memory.part_d.evidence_alignment import EvidenceAlignmentCalculator
from ra9.runtime.agent_factory import create_agents_from_smartnn_plan
from ra9.memory.part_d.models import AgentOutput, EvidenceObject, EvidenceType
from ra9.events.bus import create_event_bus
from ra9.events.schema import JobStartedEvent, AgentTokenEvent, AgentFinishedEvent, FinalizedEvent
from ra9.config import get_config
from ra9.security.pii_redactor import PIIRedactor
from ra9.security.consent_validator import ConsentValidator, ConsentType
from ra9.security.tool_permit_manager import ToolPermitManager
from ra9.security.rate_limiter import RateLimiter
from ra9.meta.smartnn.controller import create_controller as create_smartnn_controller
from ra9.meta.smartnn.safety_guard import SafetyGuard
from ra9.meta.smartnn.action_schema import Action


class Orchestrator:
    def __init__(self) -> None:
        self.memory = MemoryManager()
        # Import AgentRouter here to avoid circular import
        from ra9.agents.pool import AgentRouter
        self.router = AgentRouter()
        self.council = Council()
        self.verifier = EvidenceVerifier()
        self.claims = ClaimExtractor()
        self.aligner = EvidenceAlignmentCalculator()
        self.event_bus = create_event_bus()
        self.config = get_config()
        
        # Security components
        self.pii_redactor = PIIRedactor()
        self.consent_validator = ConsentValidator()
        self.tool_permit_manager = ToolPermitManager()
        self.rate_limiter = RateLimiter()
        
        # Smart NN Meta-Controller (optional)
        self.smartnn_controller = create_smartnn_controller()
        self.safety_guard = SafetyGuard() if self.smartnn_controller else None

    def handle_query(
        self,
        user_id: str,
        session_id: str,
        text: str,
        mode: str = "concise",
        loop_depth: int = 1,
        allow_memory_write: bool = True,
        provided_job_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        start = time.time()
        job_id = provided_job_id or f"job-{uuid.uuid4()}"

        # 1) Context snapshot
        ctx = self.memory.build_context_snapshot(user_id=user_id, query=text, k=8)
        context_snapshot_hash = ctx["memory_snapshot_hash"]

        # 2) Router & agent shortlist
        agents, cwm_weights = self.router.select_agents(text=text, mode=mode)

        # 3) Agent dispatch (synchronous MVP)
        candidates: List[AgentOutput] = []
        for agent in agents:
            out = agent.run(job_id=job_id, user_id=user_id, text=text, context=ctx)
            candidates.append(out)

        # 4) Evidence verification from provenance
        evidence: List[EvidenceObject] = []
        for cand in candidates:
            for prov_key, prov in (cand.provenance or {}).items():
                # In a full impl, provenance elements carry signed payloads.
                # Here we only handle textual evidence from memory manager.
                content = prov.get("content")
                if not content:
                    continue
                e = self.verifier.sign_evidence(
                    content=content,
                    signer_id=prov.get("signer_id", "memory_manager"),
                    evidence_type=EvidenceType.SEMANTIC,
                    source=prov.get("source", "memory")
                )
                evidence.append(e)

        verified: List[EvidenceObject] = []
        for e in evidence:
            if self.verifier.verify_signature(e).valid:
                verified.append(e)

        # 5) Claims & alignment
        for idx, cand in enumerate(candidates):
            if not cand.claims:
                extracted = self.claims.extract_claims(cand.text)
                candidates[idx].claims = extracted

        # Alignment scores can be computed inside council; kept here for extensibility

        # 6) Council evaluation
        result = self.council.evaluate(
            job_id=job_id,
            candidates=candidates,
            evidence=verified,
            context={"query": text, "context_snapshot_hash": context_snapshot_hash},
            cwm_weights=cwm_weights,
            agent_trust_map={},
        )
        
        # Store external JSON data for replay and audit
        if result and hasattr(result, 'event_id'):
            # The council evaluation already stored the reflective log
            # We need to update it with external JSON data for replay
            from ra9.memory.part_d.storage import ReflectiveStorage
            reflective = ReflectiveStorage()
            
            # Get the most recent log entry for this job
            logs = reflective.query_entries(job_id=job_id, limit=1)
            if logs:
                entry = logs[0]
                # Update with external JSON data
                entry.query_json = {
                    "text": text,
                    "mode": mode, 
                    "user_id": user_id,
                    "session_id": session_id,
                    "loop_depth": loop_depth,
                    "allow_memory_write": allow_memory_write
                }
                entry.context_snapshot = ctx
                
                # Update the existing database entry with external JSON
                reflective.storage.update_reflective_log_external_data(
                    event_id=entry.event_id,
                    query_json=entry.query_json,
                    context_snapshot=entry.context_snapshot
                )

        # 7) Return externalized envelope
        if result is None:
            return None

        elapsed = int((time.time() - start) * 1000)
        return {
            "jobId": job_id,
            "status": str(result.status),
            "approved": result.approved,
            "final_score": result.final_score,
            "coherence": result.coherence_score,
            "processing_time_ms": elapsed,
            "selected": result.selected_candidate.dict() if result.selected_candidate else None,
            "context_snapshot_hash": context_snapshot_hash,
            "timestamp": to_external_timestamp(int(time.time())),
        }
    
    async def handle_query_streaming(
        self,
        user_id: str,
        session_id: str,
        text: str,
        mode: str = "concise",
        loop_depth: int = 1,
        allow_memory_write: bool = True,
        provided_job_id: Optional[str] = None,
        agent_mode: str = "hybrid",
        ollama_host: Optional[str] = None,
        ollama_model: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Streaming version of handle_query with event publishing
        
        Args:
            user_id: User identifier
            session_id: Session identifier
            text: Query text
            mode: Processing mode
            loop_depth: Maximum repair iterations
            allow_memory_write: Whether to allow memory writes
            provided_job_id: Optional job ID
            agent_mode: Agent mode (real|stub|hybrid)
            
        Returns:
            Final result dictionary
        """
        start_time = time.time()  # Track start time for processing_time_ms
        start = start_time  # Keep for backward compatibility
        job_id = provided_job_id or f"job-{uuid.uuid4()}"
        
        try:
            # Security checks
            await self._perform_security_checks(user_id, text, allow_memory_write)
            
            # PII redaction
            redaction_result = self.pii_redactor.redact_text(text)
            redacted_text = redaction_result["redacted_text"]
            
            # Publish job started event
            await self.event_bus.publish(
                "job.started",
                job_id,
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "text": redacted_text,
                    "original_text": text,
                    "mode": mode,
                    "loop_depth": loop_depth,
                    "allow_memory_write": allow_memory_write,
                    "agent_mode": agent_mode,
                    "seed": 42 if self.config.deterministic_mode else None,
                    "model_versions": {"ollama": "qwen3:8b"},
                    "pii_redacted": redaction_result["redaction_count"] > 0,
                    "redaction_count": redaction_result["redaction_count"]
                }
            )
            
            # 0) Memory Intent Classification (Part A) - Always run first
            # Use Cognitive Memory Intent Classifier (LLM-based, not regex)
            # Direct imports to avoid numpy/pandas dependency issues
            import sys
            import importlib.util
            import os
            
            # Use cognitive classifier that reasons about intent, not pattern matching
            from ra9.router.cognitive_mic import CognitiveMemoryIntentClassifier
            
            # Direct import of CognitiveWriteScoreGating to avoid __init__.py chain
            # File is at: F:\test-ra9\ra9\runtime\orchestrator.py
            # Target is: F:\test-ra9\ra9\memory\part_a\cognitive_gating.py
            current_dir = os.path.dirname(os.path.abspath(__file__))  # .../ra9/runtime/
            ra9_dir = os.path.dirname(current_dir)  # .../ra9/
            cg_path = os.path.join(ra9_dir, "memory", "part_a", "cognitive_gating.py")
            cg_path = os.path.abspath(cg_path)
            
            spec_cg = importlib.util.spec_from_file_location("cognitive_gating", cg_path)
            cg_module = importlib.util.module_from_spec(spec_cg)
            sys.modules["cognitive_gating"] = cg_module
            spec_cg.loader.exec_module(cg_module)
            CognitiveWriteScoreGating = cg_module.CognitiveWriteScoreGating
            GateDecision = cg_module.GateDecision
            
            # Cognitive intent classification - uses LLM reasoning + SNN hints
            mic = CognitiveMemoryIntentClassifier()
            
            # Build context for cognitive analysis
            classification_context = {
                "previous_query": None,  # Could add conversation history here
                "session_memory": None   # Could add session context here
            }
            
            # Get SNN memory routing hint if SmartNN is enabled
            snn_memory_hint = None
            if self.smartnn_controller:
                # Build minimal state for SNN to predict memory routing
                snn_state = {
                    "query": text,
                    "context": {},  # Minimal context for memory routing
                    "mode": mode,
                    "user_id": user_id,
                    "safety_flags": {
                        "contains_sensitive_keywords": bool(self.pii_redactor.detect_pii(text))
                    }
                }
                snn_action = self.smartnn_controller.plan(snn_state)
                if snn_action:
                    # SNN predicts memory routing via do_memory_fetch flag
                    # High confidence in memory fetch suggests write intent
                    snn_memory_hint = {
                        "should_fetch_memory": snn_action.do_memory_fetch,
                        "confidence": 0.8 if snn_action.do_memory_fetch else 0.3,  # SNN suggests memory needed
                        "source": "smartnn"
                    }
                    classification_context["snn_memory_hint"] = snn_memory_hint
            
            intent_result = await mic.classify_async(text, context=classification_context)
            
            # If SNN suggests memory fetch with high confidence, boost write intent confidence
            if snn_memory_hint and snn_memory_hint.get("should_fetch_memory") and intent_result.intent_type == "write":
                # Boost confidence when SNN and LLM agree on write intent
                intent_result.confidence = min(0.95, intent_result.confidence + 0.1)
            
            await self.event_bus.publish(
                "memory.intent.classified",
                job_id,
                {
                    "intent_type": intent_result.intent_type,
                    "confidence": intent_result.confidence,
                    "slot_key": intent_result.slot_key,
                    "slot_value": intent_result.slot_value,
                    "explicit_write": intent_result.explicit_write_flag,
                    "reasoning": intent_result.reasoning or "Cognitive analysis completed"
                }
            )
            
            # Fast path decision: Use cognitive evaluation, not hardcoded thresholds
            # Fast path if cognitive components agree this is a simple, high-confidence operation
            can_use_fast_path = False
            fast_path_reason = None
            
            if intent_result.intent_type == "write":
                # Cognitive gating evaluation
                gating = CognitiveWriteScoreGating()
                gate_decision = await gating.evaluate_async(
                    text=text,
                    explicit=intent_result.explicit_write_flag,
                    context=classification_context,
                    intent_result=intent_result
                )
                
                # Cognitive fast path decision:
                # - Gating must ALLOW (not just score-based, but reasoning-based)
                # - Both MIC and Gating must have high confidence
                # - Query should be relatively simple (not a complex multi-part statement)
                query_complexity = len(text.split())  # Simple heuristic
                
                if (gate_decision.decision == GateDecision.ALLOW and
                    gate_decision.allowed and
                    intent_result.confidence >= 0.75 and  # High cognitive confidence
                    gate_decision.confidence >= 0.75 and
                    query_complexity <= 20):  # Not too complex
                    
                    can_use_fast_path = True
                    fast_path_reason = (
                        f"cognitive_fast_path: "
                        f"MIC(conf={intent_result.confidence:.2f}, reasoning='{intent_result.reasoning[:50] if intent_result.reasoning else 'N/A'}') + "
                        f"Gating(conf={gate_decision.confidence:.2f}, decision=ALLOW, reasoning='{gate_decision.reasoning[:50] if gate_decision.reasoning else 'N/A'}')"
                    )
            
            if can_use_fast_path:
                # Fast path: High-confidence write that passed cognitive gating
                await self.event_bus.publish(
                    "simple.query.detected",
                    job_id,
                    {"reason": fast_path_reason, "message": f"Cognitive fast path: {fast_path_reason}"}
                )
                
                try:
                    response_text = ""
                    key = intent_result.slot_key
                    value = intent_result.slot_value.strip()
                    
                    # Write to memory (Part A - Working Memory)
                    if allow_memory_write and gate_decision.allowed:
                        self.memory.write_to_working_memory(
                            user_id=user_id,
                            key=key,
                            value=value,
                            metadata={
                                "source": "cognitive_fast_path",
                                "job_id": job_id,
                                "mic_confidence": intent_result.confidence,
                                "gating_confidence": gate_decision.confidence,
                                "importance": gate_decision.score  # Use gating score to determine CWM vs semantic storage
                            }
                        )
                        
                        await self.event_bus.publish(
                            "memory.store",
                            job_id,
                            {
                                "type": "part_a",
                                "key": key,
                                "content": value[:50] + "..." if len(value) > 50 else value,
                                "importance": gate_decision.score,
                                "message": f"Memory written (fast path): {key} = {value[:30]}..."
                            }
                        )
                        
                        # Generate simple confirmation using LLM for natural response
                        from ra9.agents.llm_worker import LLMWorker
                        from ra9.llm.adapter import create_llm_adapter
                        
                        try:
                            llm_adapter = create_llm_adapter()
                            simple_agent = LLMWorker("simple_response", llm_adapter, self.event_bus)
                            
                            await self.event_bus.publish(
                                "agent.selected",
                                job_id,
                                {"agent_id": "simple_response", "agent_type": "LLMWorker", "fast_path": True}
                            )
                            
                            # Simple prompt for confirmation
                            confirmation_prompt = f"User said: '{text}'. They want me to remember that their {key} is {value}. Generate a brief, friendly confirmation (1-2 sentences max)."
                            simple_ctx = {"_internal_hits": []}
                            result_output = await simple_agent.run_streaming(
                                job_id=job_id, 
                                user_id=user_id, 
                                text=confirmation_prompt, 
                                context=simple_ctx
                            )
                            
                            if result_output and result_output.text and result_output.text.strip():
                                response_text = result_output.text
                            else:
                                response_text = f"Got it! I'll remember that your {key} is {value}."
                        except Exception:
                            # Fallback if LLM fails
                            response_text = f"Got it! I'll remember that your {key} is {value}."
                    else:
                        response_text = "I understood what you wanted to save, but memory write is not allowed."
                    
                    # Create result output
                    from ra9.memory.part_d.models import AgentOutput
                    result_output = AgentOutput(
                        candidate_id="fast_path_c1",
                        job_id=job_id,
                        agent_id="simple_response",
                        text=response_text,
                        agent_confidence=gate_decision.confidence,
                        provenance={},
                        reasoning_trace=f"cognitive_fast_path_{fast_path_reason}",
                        speculative=False,
                        claims=[]
                    )
                    
                    await self.event_bus.publish(
                        "agent.finished",
                        job_id,
                        {
                            "agent_id": "simple_response",
                            "candidate_id": result_output.candidate_id,
                            "score": result_output.agent_confidence,
                            "text_preview": result_output.text[:100] + "..." if len(result_output.text) > 100 else result_output.text,
                            "fast_path": True
                        }
                    )
                    
                    await self.event_bus.publish(
                        "finalized",
                        job_id,
                        {
                            "final_text": result_output.text,
                            "confidence": result_output.agent_confidence,
                            "final_score": result_output.agent_confidence,
                            "selected_text": result_output.text,
                            "approved": True,
                            "speculative": False,
                            "fast_path": True,
                            "processing_time_ms": int((time.time() - start) * 1000)
                        }
                    )
                    
                    return {
                        "jobId": job_id,
                        "status": "COMPLETED",
                        "approved": True,
                        "final_score": result_output.agent_confidence,
                        "coherence": 1.0,
                        "processing_time_ms": int((time.time() - start) * 1000),
                        "selected": result_output.dict(),
                        "context_snapshot_hash": "",
                        "timestamp": to_external_timestamp(int(time.time())),
                        "fast_path": True
                    }
                except Exception as e:
                    # Fall back to full pipeline if fast path fails
                    await self.event_bus.publish(
                        "simple.query.fallback",
                        job_id,
                        {"error": str(e), "message": "Cognitive fast path failed, falling back to full pipeline"}
                    )
                    # Continue to full pipeline below
            
            # Handle explicit write intent (Part A) - Only if not already handled by fast path
            if intent_result.intent_present and intent_result.intent_type == "write" and intent_result.slot_key and intent_result.slot_value:
                # Use cognitive gating (if not already evaluated in fast path)
                if 'gate_decision' not in locals():
                    gating = CognitiveWriteScoreGating()
                    gate_decision = await gating.evaluate_async(
                        text=text,
                        explicit=intent_result.explicit_write_flag,
                        context=classification_context,
                        intent_result=intent_result
                    )
                
                await self.event_bus.publish(
                    "memory.write.gated",
                    job_id,
                    {
                        "decision": gate_decision.decision.value,
                        "confidence": gate_decision.confidence,
                        "reason": gate_decision.reason,
                        "reasoning": gate_decision.reasoning or "Cognitive evaluation completed",
                        "score": gate_decision.score
                    }
                )
                
                if gate_decision.decision.value == "allow" and allow_memory_write:
                    # Use memory manager instead of direct WorkingMemory import to avoid numpy issues
                    self.memory.write_to_working_memory(
                        user_id=user_id,
                        key=intent_result.slot_key,
                        value=intent_result.slot_value,
                        metadata={
                            "source": "orchestrator_full_pipeline",
                            "job_id": job_id,
                            "mic_confidence": intent_result.confidence,
                            "gating_confidence": gate_decision.confidence,
                            "importance": gate_decision.score,  # Use gating score to determine CWM vs semantic storage
                            "ttl": 3600.0
                        }
                    )
                    
                    await self.event_bus.publish(
                        "memory.store",
                        job_id,
                        {
                            "type": "part_a",
                            "key": intent_result.slot_key,
                            "content": intent_result.slot_value,
                            "importance": gate_decision.confidence,
                            "message": f"Memory written to Part A (Working Memory): {intent_result.slot_key} = {intent_result.slot_value}"
                        }
                    )
            
            # 1) Context snapshot - with READ intent handling
            await self.event_bus.publish(
                "context.analysis",
                job_id,
                {"step": "building_context_snapshot", "content": "Querying memory layers...", "insights": []}
            )
            
            # For READ intents, pass slot_key to recall - MemoryManager handles adaptive matching
            slot_key_for_recall = intent_result.slot_key if intent_result.intent_type == "read" else None
            ctx = self.memory.build_context_snapshot(
                user_id=user_id, 
                query=text, 
                k=8,
                slot_key=slot_key_for_recall  # Pass raw slot_key, MemoryManager handles matching
            )
            context_snapshot_hash = ctx["memory_snapshot_hash"]
            
            # Emit memory recall events
            for hit in ctx.get("_internal_hits", []):
                await self.event_bus.publish(
                    "memory.recall",
                    job_id,
                    {
                        "key": hit.get("id", ""),
                        "content": hit.get("content", "")[:100],
                        "relevance": hit.get("score", 0.0),
                        "source": "context_snapshot",
                        "message": f"Recalled from memory: {hit.get('content', '')[:50]}..."
                    }
                )
            
            await self.event_bus.publish(
                "context.analysis",
                job_id,
                {
                    "step": "context_snapshot_complete",
                    "content": f"Context snapshot built with {len(ctx.get('_internal_hits', []))} memory hits",
                    "insights": [f"Snapshot hash: {context_snapshot_hash[:8]}..."]
                }
            )
            
            # READ fast path: first try WorkingMemory; if absent, try SemanticMemory
            if intent_result.intent_type == "read":
                internal_hits = ctx.get("_internal_hits", [])
                # Filter out stub fallbacks - only use real memory
                wm_hits = [h for h in internal_hits if h.get("source") == "working_memory" and h.get("value")]
                sem_hits = [h for h in internal_hits if h.get("source") == "semantic_memory" and h.get("value")]
                chosen_hit = None
                
                if wm_hits:
                    # WorkingMemory has highest priority
                    chosen_hit = wm_hits[0]
                elif sem_hits:
                    # MemoryManager already did semantic/learned matching, just pick best hit
                    # If slot_key provided, prefer hits that match it (already matched by MemoryManager)
                    if intent_result.slot_key:
                        # Filter by slot_key if available (MemoryManager already matched semantically)
                        query_key_norm = intent_result.slot_key.lower().strip().replace(" ", "_")
                        keyed = [h for h in sem_hits if h.get("key") and h.get("value")]
                        if keyed:
                            # Use semantic matching from MemoryManager - pick highest score
                            chosen_hit = sorted(keyed, key=lambda x: x.get("score", 0), reverse=True)[0]
                        else:
                            # Fallback to highest scoring hit
                            chosen_hit = sorted(sem_hits, key=lambda x: x.get("score", 0), reverse=True)[0]
                    else:
                        # No slot_key, use highest scoring semantic hit
                        chosen_hit = sorted(sem_hits, key=lambda x: x.get("score", 0), reverse=True)[0]

                if chosen_hit:
                    key = chosen_hit.get("key") or (intent_result.slot_key or "item")
                    value = chosen_hit.get("value")
                    # Generate natural response - no hardcoded key types
                    # Use generic template that works for any key
                    answer_text = f"You told me your {key} is {value}."
                    
                    await self.event_bus.publish(
                        "memory.read.fast_path",
                        job_id,
                        {"key": key, "value": value, "source": chosen_hit.get("source"), "message": "Answered from memory"}
                    )
                    from ra9.memory.part_d.models import AgentOutput, EvaluationResult, EvaluationStatus
                    agent_output = AgentOutput(
                        candidate_id="read_fast_path_c1",
                        job_id=job_id,
                        agent_id="memory_reader",
                        agent_type="system",
                        text=answer_text,
                        agent_confidence=0.9,
                        metadata={"source": chosen_hit.get("source"), "slot_key": key}
                    )
                    result = EvaluationResult(
                        event_id=str(uuid.uuid4()),
                        job_id=job_id,
                        approved=True,
                        final_score=0.8,
                        coherence_score=1.0,
                        status=EvaluationStatus.COMPLETED,
                        selected_candidate=agent_output,
                        speculative=False,
                        processing_time_ms=int((time.time() - start_time) * 1000),
                        error_message=None
                    )
                    # Finalize and return early
                    await self._finalize_and_emit(job_id, result, answer_text, user_id, session_id, loop_depth, allow_memory_write, ctx)
                    return {"job_id": job_id, "answer": answer_text, "result": result}
            
            # 2) Smart NN planning (if enabled) or Router & agent shortlist
            self.router.event_bus = self.event_bus
            
            smartnn_action: Optional[Action] = None
            if self.smartnn_controller:
                await self.event_bus.publish(
                    "smartnn.planning",
                    job_id,
                    {"message": "Smart NN planning started", "model_version": self.smartnn_controller.get_model_version()}
                )
                # Build state for Smart NN
                smartnn_state = {
                    "query": text,
                    "context": ctx,
                    "mode": mode,
                    "user_id": user_id,
                    "previous_coherence": None,  # Would come from previous iteration
                    "previous_repair_count": None,  # Would come from previous iteration
                    "system_load": None,  # Would come from system monitoring
                    "safety_flags": {
                        "contains_sensitive_keywords": bool(self.pii_redactor.detect_pii(text)),
                        "flagged_by_safety_precheck": False  # Would come from safety checks
                    },
                    "user_preferences": {
                        "privacy_mode": False,  # Would come from user settings
                        "allow_memory_write": allow_memory_write
                    }
                }
                
                # Get Smart NN plan
                smartnn_action = self.smartnn_controller.plan(smartnn_state)
                
                if smartnn_action and self.safety_guard:
                    # Validate and sanitize action
                    is_valid, reason = self.safety_guard.validate_action(smartnn_action, {
                        "user_id": user_id,
                        "allow_memory_write": allow_memory_write
                    })
                    
                    if not is_valid:
                        await self.event_bus.publish(
                            "smartnn.action.rejected",
                            job_id,
                            {"reason": reason, "action": smartnn_action.to_dict()}
                        )
                        smartnn_action = None  # Fall back to baseline
                    else:
                        # Sanitize to ensure safety
                        smartnn_action = self.safety_guard.sanitize_action(smartnn_action, {
                            "user_id": user_id,
                            "allow_memory_write": allow_memory_write
                        })
                        
                        await self.event_bus.publish(
                            "smartnn.action.accepted",
                            job_id,
                            {"action": smartnn_action.to_dict(), "message": "Smart NN plan accepted"}
                        )
            
            # Use Smart NN plan if available; if not, synthesize a minimal plan to avoid baseline router
            if not smartnn_action:
                try:
                    # Minimal synthesized plan: single logic agent, depth=1
                    smartnn_action = Action(agent_list=["logic_v1"], depth_budget=1, time_budgets={})
                    await self.event_bus.publish(
                        "smartnn.plan.synthesized",
                        job_id,
                        {"action": smartnn_action.to_dict(), "message": "Synthesized minimal SmartNN plan (fallback)"}
                    )
                except Exception:
                    smartnn_action = None

            if smartnn_action:
                await self.event_bus.publish(
                    "smartnn.plan.applied",
                    job_id,
                    {"action": smartnn_action.to_dict(), "message": "Using Smart NN plan"}
                )
                # Create agents directly from SmartNN plan (no router call)
                agents, cwm_weights = create_agents_from_smartnn_plan(
                    smartnn_action=smartnn_action,
                    agent_mode=agent_mode,
                    ollama_host=ollama_host,
                    ollama_model=ollama_model,
                    event_bus=self.event_bus
                )
                
                # Store Smart NN plan for logging
                smartnn_plan_dict = smartnn_action.to_dict()
                
                # Apply SmartNN depth_budget if provided
                if hasattr(smartnn_action, 'depth_budget'):
                    loop_depth = smartnn_action.depth_budget
            else:
                # Absolute fallback: use stub logic worker with default weights
                from ra9.agents.pool import LogicWorker
                agents = [LogicWorker("logic_v1")]
                cwm_weights = {"agent_weights": {}, "axis_weights": {}}
                smartnn_plan_dict = None
            
            # 3) Agent dispatch with streaming
            candidates: List[AgentOutput] = []
            for agent in agents:
                agent_id = getattr(agent, 'agent_id', type(agent).__name__)
                await self.event_bus.publish(
                    "agent.selected",
                    job_id,
                    {"agent_id": agent_id, "agent_type": type(agent).__name__}
                )
                
                if hasattr(agent, 'run_streaming'):
                    # Use streaming version for Ollama workers
                    out = await agent.run_streaming(job_id=job_id, user_id=user_id, text=text, context=ctx)
                else:
                    # Use regular version for stub workers
                    out = agent.run(job_id=job_id, user_id=user_id, text=text, context=ctx)
                candidates.append(out)
                
                await self.event_bus.publish(
                    "agent.finished",
                    job_id,
                    {
                        "agent_id": agent_id,
                        "candidate_id": out.candidate_id,
                        "score": out.agent_confidence,
                        "text_preview": out.text[:100] + "..." if len(out.text) > 100 else out.text
                    }
                )
            
            # 4) Evidence verification from provenance + semantic/context hits
            evidence: List[EvidenceObject] = []
            for cand in candidates:
                for prov_key, prov in (cand.provenance or {}).items():
                    content = prov.get("content")
                    if not content:
                        continue
                    e = self.verifier.sign_evidence(
                        content=content,
                        signer_id=prov.get("signer_id", "memory_manager"),
                        evidence_type=EvidenceType.SEMANTIC,
                        source=prov.get("source", "memory")
                    )
                    evidence.append(e)
            # Also include semantic/context hits as evidence
            for hit in ctx.get("_internal_hits", [])[:8]:
                content = hit.get("content")
                if not content:
                    continue
                source = hit.get("source", "memory")
                confidence = float(hit.get("score", 0.7))
                e = self.verifier.sign_evidence(
                    content=content,
                    signer_id="memory_manager",
                    evidence_type=EvidenceType.SEMANTIC,
                    source=source,
                    confidence=confidence
                )
                evidence.append(e)
            
            verified: List[EvidenceObject] = []
            for e in evidence:
                if self.verifier.verify_signature(e).valid:
                    verified.append(e)
            
            # 5) Claims & alignment
            for idx, cand in enumerate(candidates):
                if not cand.claims:
                    extracted = self.claims.extract_claims(cand.text)
                    candidates[idx].claims = extracted
            
            # 6) Candidate validation before council evaluation
            import math
            import logging
            logger = logging.getLogger(__name__)
            valid_candidates = []
            for cand in candidates:
                # Validate candidate has non-empty text
                if not cand.text or not cand.text.strip():
                    logger.warning(f"Skipping candidate {cand.candidate_id} with empty text")
                    continue
                
                # Validate candidate has valid agent_id
                if not hasattr(cand, 'agent_id') or not cand.agent_id:
                    logger.warning(f"Skipping candidate {cand.candidate_id} without agent_id")
                    continue
                
                # Validate score is reasonable (not NaN/Inf)
                if hasattr(cand, 'score'):
                    if math.isnan(cand.score) or math.isinf(cand.score):
                        logger.warning(f"Resetting invalid score for candidate {cand.candidate_id}")
                        cand.score = 0.0
                
                valid_candidates.append(cand)
            
            if not valid_candidates:
                logger.error("All candidates invalid - cannot perform council evaluation")
                await self.event_bus.publish(
                    "council.evaluation.failed",
                    job_id,
                    {"reason": "All candidates invalid", "original_count": len(candidates)}
                )
                # Create a failure result with all required fields
                from ra9.memory.part_d.models import EvaluationResult, EvaluationStatus
                result = EvaluationResult(
                    event_id=str(uuid.uuid4()),
                    job_id=job_id,
                    approved=False,
                    final_score=0.0,
                    coherence_score=0.0,
                    status=EvaluationStatus.FAILED,
                    selected_candidate=None,
                    speculative=True,
                    processing_time_ms=int((time.time() - start_time) * 1000),
                    error_message="All candidates invalid - no valid text or agent_id"
                )
            else:
                # 7) Council evaluation
                await self.event_bus.publish(
                    "council.evaluation.start",
                    job_id,
                    {
                        "candidates_count": len(valid_candidates),
                        "evidence_count": len(verified),
                        "message": f"Starting council evaluation with {len(valid_candidates)} valid candidates and {len(verified)} evidence items"
                    }
                )
            
            # Prepare context with Smart NN plan if available
            council_context = {
                "query": text,
                "context_snapshot_hash": context_snapshot_hash,
                "smartnn_plan": smartnn_plan_dict,
                "smartnn_version": self.smartnn_controller.get_model_version() if self.smartnn_controller else None
            }
            
            try:
                result = self.council.evaluate(
                    job_id=job_id,
                    candidates=valid_candidates,
                    evidence=verified,
                    context=council_context,
                    cwm_weights=cwm_weights,
                    agent_trust_map={}  # TODO: Get actual trust map
                )
                
                # Validate result scores
                if result.final_score == 0.0 and result.coherence_score == 0.0:
                    logger.warning(f"Council evaluation returned 0.00 scores - result may be SPECULATIVE")
            
            except Exception as e:
                    logger.error(f"Council evaluation failed: {e}", exc_info=True)
                    await self.event_bus.publish(
                        "council.evaluation.failed",
                        job_id,
                        {"reason": str(e), "error_type": type(e).__name__}
                    )
                    # Create a failure result with all required fields
                    from ra9.memory.part_d.models import EvaluationResult, EvaluationStatus
                    result = EvaluationResult(
                        event_id=str(uuid.uuid4()),
                        job_id=job_id,
                        approved=False,
                        final_score=0.0,
                        coherence_score=0.0,
                        status=EvaluationStatus.FAILED,
                        selected_candidate=None,
                        speculative=True,
                        processing_time_ms=int((time.time() - start_time) * 1000),
                        error_message=f"Council evaluation error: {str(e)}"
            )
            
            # Emit council vote events (we'll get votes from reflective log)
            # For now, emit aggregated results as council events
            await self.event_bus.publish(
                "council.vote",
                job_id,
                {
                    "council_agent_id": "aggregated",
                    "scores": {
                        "accuracy": result.final_score,
                        "coherence": result.coherence_score,
                        "safety": 1.0,  # Assuming safe if approved
                        "relevance": result.final_score
                    },
                    "reasoning": f"Council evaluation: {'APPROVED' if result.approved else 'SPECULATIVE'} with final score {result.final_score:.2f}",
                    "message": f"Council vote: {'APPROVED' if result.approved else 'SPECULATIVE'} (score: {result.final_score:.2f}, coherence: {result.coherence_score:.2f})"
                }
            )
            
            # Publish reflection event
            await self.event_bus.publish(
                "reflection",
                job_id,
                {
                    "type": "council_evaluation_complete",
                    "content": f"Council evaluation completed: {'APPROVED' if result.approved else 'SPECULATIVE'}",
                    "insights": [
                        f"Final score: {result.final_score:.2f}",
                        f"Coherence: {result.coherence_score:.2f}",
                        f"Approved: {result.approved}"
                    ],
                    "learning": f"Evaluation logged with event_id: {result.event_id[:8]}...",
                    "event_id": result.event_id
                }
            )
            
            # Post-query memory storage (if approved and substantial)
            if result.approved and result.selected_candidate and allow_memory_write:
                selected_text = result.selected_candidate.text
                if len(selected_text) > 300:
                    await self.event_bus.publish(
                        "memory.store",
                        job_id,
                        {
                            "type": "part_c",
                            "key": f"episodic_{job_id}",
                            "content": selected_text[:100] + "...",
                            "importance": result.final_score,
                            "message": f"Memory written to Part C (Episodic Store): Conversation history stored ({len(selected_text)} chars)"
                        }
                    )
            
            # Extract response text - use selected candidate or fallback to best candidate
            response_text = ""
            if result.selected_candidate and result.selected_candidate.text:
                response_text = result.selected_candidate.text
            elif candidates:
                # Fallback: use the candidate with highest confidence
                best_candidate = max(candidates, key=lambda c: c.agent_confidence)
                response_text = best_candidate.text if best_candidate.text else ""
            
            # Publish finalized event
            await self.event_bus.publish(
                "finalized",
                job_id,
                {
                    # Keep existing fields for compatibility
                    "final_text": response_text,
                    "confidence": result.final_score,
                    # Add fields expected by interactive dashboard
                    "final_score": result.final_score,
                    "selected_text": response_text,
                    "evidence_refs": [e.evidence_id for e in verified],
                    "reflective_id": result.event_id,
                    "approved": result.approved,
                    "speculative": result.speculative,
                    "processing_time_ms": int((time.time() - start) * 1000)
                }
            )
            
            # Ensure we have a selected candidate for return
            selected_for_return = result.selected_candidate
            if not selected_for_return and candidates:
                # Fallback to best candidate by confidence
                selected_for_return = max(candidates, key=lambda c: c.agent_confidence)
            
            return {
                "jobId": job_id,
                "status": str(result.status),
                "approved": result.approved,
                "final_score": result.final_score,
                "coherence": result.coherence_score,
                "processing_time_ms": int((time.time() - start) * 1000),
                "selected": selected_for_return.dict() if selected_for_return else None,
                "context_snapshot_hash": context_snapshot_hash,
                "timestamp": to_external_timestamp(int(time.time())),
            }
            
        except Exception as e:
            # Publish error event
            await self.event_bus.publish(
                "error",
                job_id,
                {
                    "error_type": type(e).__name__,
                    "message": str(e),
                    "stack_trace": str(e.__traceback__) if hasattr(e, '__traceback__') else None
                }
            )
            raise
    
    async def _finalize_and_emit(
        self,
        job_id: str,
        result,
        response_text: str,
        user_id: str,
        session_id: str,
        loop_depth: int,
        allow_memory_write: bool,
        context_snapshot: Dict[str, Any],
    ) -> None:
        """Emit reflection/learning/finalized events for fast-path returns."""
        try:
            # Reflection + learning events (minimal)
            await self.event_bus.publish(
                "reflection",
                job_id,
                {
                    "reflection": f"Council evaluation completed: {'APPROVED' if result.approved else 'REJECTED'}",
                    "final_score": result.final_score,
                    "coherence_score": result.coherence_score,
                }
            )
            await self.event_bus.publish(
                "learning",
                job_id,
                {
                    "learning": f"Evaluation logged with event_id: {result.event_id[:8]}...",
                    "event_id": result.event_id,
                }
            )
            # Finalized event
            await self.event_bus.publish(
                "finalized",
                job_id,
                {
                    "final_text": response_text,
                    "confidence": result.final_score,
                    "final_score": result.final_score,
                    "selected_text": response_text,
                    "evidence_refs": [],
                    "reflective_id": result.event_id,
                    "approved": result.approved,
                    "speculative": result.speculative,
                    "processing_time_ms": int(getattr(result, 'processing_time_ms', 0)),
                }
            )
        except Exception:
            # Do not fail the fast path if events fail
            pass

    async def _perform_security_checks(self, user_id: str, text: str, allow_memory_write: bool):
        """Perform security checks before processing"""
        # Rate limiting
        rate_status = self.rate_limiter.check_rate_limit(user_id)
        if not rate_status.allowed:
            raise RuntimeError(f"Rate limit exceeded. Retry after {rate_status.retry_after} seconds")
        
        # Memory consent validation
        if allow_memory_write:
            consent_result = self.consent_validator.validate_memory_operation(
                user_id, "write"
            )
            if not consent_result["valid"]:
                raise RuntimeError("Memory write consent required")
        
        # Tool permit validation (if any tools are used)
        # This would be expanded based on actual tool usage
        
        # Additional security checks can be added here
        pass


