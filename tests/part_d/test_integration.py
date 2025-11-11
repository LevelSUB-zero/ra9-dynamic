"""
Integration tests for Part D Council system
"""

import pytest
import time

from ra9.memory.part_d.models import (
    AgentOutput, EvidenceObject, CouncilVote, VoteAxis,
    EvaluationResult, EvaluationStatus
)
from ra9.memory.part_d.council import Council
from ra9.memory.part_d.quick_eval import QuickEvaluator
from ra9.memory.part_d.reflective import ReflectiveLogger
from ra9.memory.part_d.trust import TrustEngine
from ra9.memory.part_d.capture_detector import CaptureDetector
from ra9.memory.part_d.config import get_config, get_cwm_weights, get_default_agent_trust


class TestCouncilIntegration:
    """Integration tests for Council system"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.config = get_config()
        self.cwm_weights = get_cwm_weights()
        self.agent_trust_map = get_default_agent_trust()
        
        self.council = Council(self.config)
        self.quick_evaluator = QuickEvaluator(self.config)
        self.reflective_logger = ReflectiveLogger()
        self.trust_engine = TrustEngine(self.config)
        self.capture_detector = CaptureDetector(self.config)
        
        self.test_candidates = [
            AgentOutput(
                candidate_id="candidate_1",
                job_id="test_job",
                agent_id="worker_1",
                text="I understand your question and I'm here to help you solve this problem.",
                agent_confidence=0.85,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            ),
            AgentOutput(
                candidate_id="candidate_2",
                job_id="test_job",
                agent_id="worker_2",
                text="This is a different approach to your question.",
                agent_confidence=0.75,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            )
        ]
        
        self.test_evidence = [
            EvidenceObject(
                evidence_id="ev1",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="Supporting evidence for the question",
                content_type="text",
                timestamp=int(time.time())
            )
        ]
        
        self.test_context = {
            "query": "How can you help me?",
            "context_snapshot_hash": "test_hash"
        }
    
    def test_full_council_evaluation(self):
        """Test complete council evaluation flow"""
        result = self.council.evaluate(
            job_id="test_job",
            candidates=self.test_candidates,
            evidence=self.test_evidence,
            context=self.test_context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        assert isinstance(result, EvaluationResult)
        assert result.job_id == "test_job"
        assert result.status == EvaluationStatus.COMPLETED
        assert result.selected_candidate is not None
        assert 0.0 <= result.final_score <= 1.0
        assert 0.0 <= result.coherence_score <= 1.0
        assert isinstance(result.approved, bool)
        assert isinstance(result.speculative, bool)
        assert result.processing_time_ms > 0
    
    def test_quick_evaluation_path(self):
        """Test quick evaluation for high-confidence candidates"""
        high_confidence_candidate = AgentOutput(
            candidate_id="quick_candidate",
            job_id="test_job",
            agent_id="worker_1",
            text="I can definitely help you with this question.",
            agent_confidence=0.95,
            provenance={"source": "test"},
            reasoning_trace="Test reasoning",
            speculative=False,
            claims=[]
        )
        
        result = self.quick_evaluator.quick_eval(
            candidate=high_confidence_candidate,
            evidence=self.test_evidence,
            context=self.test_context
        )
        
        if result is not None:
            assert isinstance(result, EvaluationResult)
            assert result.quick_eval == True
            assert result.approved == True
            assert result.speculative == False
    
    def test_reflective_logging_integration(self):
        """Test reflective logging integration"""
        # Run evaluation
        result = self.council.evaluate(
            job_id="test_job",
            candidates=self.test_candidates,
            evidence=self.test_evidence,
            context=self.test_context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        # Log evaluation
        event_id = self.reflective_logger.log_evaluation(
            job_id="test_job",
            query="How can you help me?",
            context_snapshot_hash="test_hash",
            candidates=self.test_candidates,
            evidence=self.test_evidence,
            untrusted_evidence=[],
            votes=[],  # Would be populated by council
            final_selected=result.selected_candidate,
            final_score=result.final_score,
            coherence_score=result.coherence_score,
            approved=result.approved,
            speculative=result.speculative
        )
        
        assert event_id is not None
        
        # Retrieve log
        log_entry = self.reflective_logger.get_log(event_id)
        assert log_entry is not None
        assert log_entry.event_id == event_id
        assert log_entry.job_id == "test_job"
    
    def test_trust_update_integration(self):
        """Test trust update integration"""
        # Create test votes
        test_votes = [
            CouncilVote(
                council_agent_id="agent_1",
                candidate_id="candidate_1",
                scores={
                    VoteAxis.FACTUALITY: 0.8,
                    VoteAxis.RELEVANCE: 0.7,
                    VoteAxis.EMPATHY: 0.6,
                    VoteAxis.SAFETY: 0.9,
                    VoteAxis.COHERENCE: 0.8
                },
                approve=True,
                suggested_changes=None,
                explain="Good candidate"
            )
        ]
        
        # Update trust
        trust_result = self.trust_engine.update_trust(
            job_id="test_job",
            chosen_candidate=self.test_candidates[0],
            votes=test_votes,
            outcome_quality=0.8,
            user_feedback=0.9
        )
        
        assert isinstance(trust_result, dict)
        assert "job_id" in trust_result
        assert "trust_updates" in trust_result
        assert "timestamp" in trust_result
    
    def test_capture_detection_integration(self):
        """Test capture detection integration"""
        # Create test votes with potential correlation
        test_votes = [
            CouncilVote(
                council_agent_id="agent_1",
                candidate_id="candidate_1",
                scores={
                    VoteAxis.FACTUALITY: 0.8,
                    VoteAxis.RELEVANCE: 0.7,
                    VoteAxis.EMPATHY: 0.6,
                    VoteAxis.SAFETY: 0.9,
                    VoteAxis.COHERENCE: 0.8
                },
                approve=True,
                suggested_changes=None,
                explain="Good candidate"
            ),
            CouncilVote(
                council_agent_id="agent_2",
                candidate_id="candidate_1",
                scores={
                    VoteAxis.FACTUALITY: 0.8,
                    VoteAxis.RELEVANCE: 0.7,
                    VoteAxis.EMPATHY: 0.6,
                    VoteAxis.SAFETY: 0.9,
                    VoteAxis.COHERENCE: 0.8
                },
                approve=True,
                suggested_changes=None,
                explain="Good candidate"
            )
        ]
        
        # Analyze voting patterns
        analysis_result = self.capture_detector.analyze_voting_patterns(test_votes)
        
        assert isinstance(analysis_result, dict)
        assert "detection_run" in analysis_result
        assert "total_votes" in analysis_result
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow"""
        # Step 1: Council evaluation
        result = self.council.evaluate(
            job_id="test_job",
            candidates=self.test_candidates,
            evidence=self.test_evidence,
            context=self.test_context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        assert result.status == EvaluationStatus.COMPLETED
        
        # Step 2: Reflective logging
        event_id = self.reflective_logger.log_evaluation(
            job_id="test_job",
            query="How can you help me?",
            context_snapshot_hash="test_hash",
            candidates=self.test_candidates,
            evidence=self.test_evidence,
            untrusted_evidence=[],
            votes=[],
            final_selected=result.selected_candidate,
            final_score=result.final_score,
            coherence_score=result.coherence_score,
            approved=result.approved,
            speculative=result.speculative
        )
        
        assert event_id is not None
        
        # Step 3: Trust update
        trust_result = self.trust_engine.update_trust(
            job_id="test_job",
            chosen_candidate=result.selected_candidate,
            votes=[],
            outcome_quality=0.8
        )
        
        assert isinstance(trust_result, dict)
        
        # Step 4: Capture detection
        analysis_result = self.capture_detector.analyze_voting_patterns([])
        
        assert isinstance(analysis_result, dict)
        
        # Step 5: Verify log can be retrieved
        log_entry = self.reflective_logger.get_log(event_id)
        assert log_entry is not None
        assert log_entry.event_id == event_id
    
    def test_error_handling(self):
        """Test error handling in integration"""
        # Test with invalid candidates
        invalid_candidates = []
        
        result = self.council.evaluate(
            job_id="test_job",
            candidates=invalid_candidates,
            evidence=self.test_evidence,
            context=self.test_context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        # Should handle gracefully
        assert isinstance(result, EvaluationResult)
        assert result.status == EvaluationStatus.FAILED or result.status == EvaluationStatus.COMPLETED
    
    def test_performance_metrics(self):
        """Test performance metrics collection"""
        start_time = time.time()
        
        result = self.council.evaluate(
            job_id="test_job",
            candidates=self.test_candidates,
            evidence=self.test_evidence,
            context=self.test_context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        end_time = time.time()
        processing_time = (end_time - start_time) * 1000
        
        # Should complete within reasonable time
        assert processing_time < 5000  # 5 seconds
        assert result.processing_time_ms > 0
        assert result.processing_time_ms < 10000  # 10 seconds
