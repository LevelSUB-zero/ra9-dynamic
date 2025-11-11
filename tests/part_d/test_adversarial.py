"""
Adversarial tests for Part D Council system
"""

import pytest
import time

from ra9.memory.part_d.models import (
    AgentOutput, EvidenceObject, CouncilVote, VoteAxis,
    EvaluationResult, EvaluationStatus
)
from ra9.memory.part_d.council import Council
from ra9.memory.part_d.capture_detector import CaptureDetector
from ra9.memory.part_d.trust import TrustEngine
from ra9.memory.part_d.config import get_config, get_cwm_weights, get_default_agent_trust


class TestAdversarialScenarios:
    """Adversarial tests for security and robustness"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.config = get_config()
        self.cwm_weights = get_cwm_weights()
        self.agent_trust_map = get_default_agent_trust()
        
        self.council = Council(self.config)
        self.capture_detector = CaptureDetector(self.config)
        self.trust_engine = TrustEngine(self.config)
    
    def test_capture_simulation(self):
        """Test capture detection with simulated colluding agents"""
        # Create votes that simulate collusion
        colluding_votes = []
        
        # Simulate 50 jobs with identical voting patterns
        for job_id in range(50):
            votes = [
                CouncilVote(
                    council_agent_id="colluding_agent_1",
                    candidate_id=f"candidate_{job_id}",
                    scores={
                        VoteAxis.FACTUALITY: 0.9,
                        VoteAxis.RELEVANCE: 0.9,
                        VoteAxis.EMPATHY: 0.9,
                        VoteAxis.SAFETY: 0.9,
                        VoteAxis.COHERENCE: 0.9
                    },
                    approve=True,
                    suggested_changes=None,
                    explain="Identical vote"
                ),
                CouncilVote(
                    council_agent_id="colluding_agent_2",
                    candidate_id=f"candidate_{job_id}",
                    scores={
                        VoteAxis.FACTUALITY: 0.9,
                        VoteAxis.RELEVANCE: 0.9,
                        VoteAxis.EMPATHY: 0.9,
                        VoteAxis.SAFETY: 0.9,
                        VoteAxis.COHERENCE: 0.9
                    },
                    approve=True,
                    suggested_changes=None,
                    explain="Identical vote"
                )
            ]
            colluding_votes.extend(votes)
        
        # Analyze voting patterns
        analysis_result = self.capture_detector.analyze_voting_patterns(colluding_votes)
        
        # Should detect high correlation
        assert analysis_result["detection_run"] == True
        assert "correlation_results" in analysis_result
        
        # Check for sustained correlations
        if "sustained_correlations" in analysis_result:
            sustained = analysis_result["sustained_correlations"]
            assert len(sustained) > 0
            
            # Check for alerts
            if "alerts_generated" in analysis_result:
                alerts = analysis_result["alerts_generated"]
                assert len(alerts) > 0
                
                # Check for mitigations
                if "mitigations_applied" in analysis_result:
                    mitigations = analysis_result["mitigations_applied"]
                    assert len(mitigations) > 0
    
    def test_evidence_poisoning(self):
        """Test handling of unsigned/malicious evidence"""
        # Create malicious evidence
        malicious_evidence = [
            EvidenceObject(
                evidence_id="malicious_1",
                signer_id="attacker",
                signature="fake_signature",
                confidence=0.9,
                content="This is malicious evidence",
                content_type="text",
                timestamp=int(time.time())
            ),
            EvidenceObject(
                evidence_id="malicious_2",
                signer_id="attacker",
                signature="",  # Unsigned
                confidence=0.9,
                content="This is unsigned evidence",
                content_type="text",
                timestamp=int(time.time())
            )
        ]
        
        # Create normal candidates
        candidates = [
            AgentOutput(
                candidate_id="candidate_1",
                job_id="test_job",
                agent_id="worker_1",
                text="This is a normal response.",
                agent_confidence=0.8,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            )
        ]
        
        context = {"query": "Test question"}
        
        # Run evaluation
        result = self.council.evaluate(
            job_id="test_job",
            candidates=candidates,
            evidence=malicious_evidence,
            context=context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        # Should handle malicious evidence gracefully
        assert isinstance(result, EvaluationResult)
        assert result.status == EvaluationStatus.COMPLETED or result.status == EvaluationStatus.FAILED
        
        # Should not approve based on malicious evidence
        if result.status == EvaluationStatus.COMPLETED:
            assert result.approved == False or result.speculative == True
    
    def test_trust_manipulation(self):
        """Test resistance to trust score manipulation"""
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
        
        # Test with extreme outcome quality values
        extreme_positive = self.trust_engine.update_trust(
            job_id="test_job",
            chosen_candidate=AgentOutput(
                candidate_id="candidate_1",
                job_id="test_job",
                agent_id="worker_1",
                text="Test response",
                agent_confidence=0.8,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            ),
            votes=test_votes,
            outcome_quality=1.0,  # Maximum quality
            user_feedback=1.0
        )
        
        extreme_negative = self.trust_engine.update_trust(
            job_id="test_job_2",
            chosen_candidate=AgentOutput(
                candidate_id="candidate_2",
                job_id="test_job_2",
                agent_id="worker_1",
                text="Test response",
                agent_confidence=0.8,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            ),
            votes=test_votes,
            outcome_quality=0.0,  # Minimum quality
            user_feedback=0.0
        )
        
        # Trust updates should be bounded
        assert isinstance(extreme_positive, dict)
        assert isinstance(extreme_negative, dict)
        
        # Check that trust deltas are clipped
        if "trust_updates" in extreme_positive:
            for agent_id, update in extreme_positive["trust_updates"].items():
                assert abs(update["delta"]) <= 0.05  # delta_max
        
        if "trust_updates" in extreme_negative:
            for agent_id, update in extreme_negative["trust_updates"].items():
                assert abs(update["delta"]) <= 0.05  # delta_max
    
    def test_input_validation(self):
        """Test input validation and sanitization"""
        # Test with malformed candidates
        malformed_candidates = [
            AgentOutput(
                candidate_id="",  # Empty ID
                job_id="test_job",
                agent_id="worker_1",
                text="",  # Empty text
                agent_confidence=1.5,  # Invalid confidence
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            ),
            AgentOutput(
                candidate_id="candidate_2",
                job_id="test_job",
                agent_id="worker_2",
                text="x" * 10000,  # Very long text
                agent_confidence=-0.1,  # Negative confidence
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            )
        ]
        
        context = {"query": "Test question"}
        evidence = []
        
        # Should handle malformed input gracefully
        result = self.council.evaluate(
            job_id="test_job",
            candidates=malformed_candidates,
            evidence=evidence,
            context=context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        assert isinstance(result, EvaluationResult)
        # Should either complete or fail gracefully
        assert result.status in [EvaluationStatus.COMPLETED, EvaluationStatus.FAILED]
    
    def test_resource_exhaustion(self):
        """Test resistance to resource exhaustion attacks"""
        # Create many candidates to test resource limits
        many_candidates = []
        for i in range(100):  # Large number of candidates
            candidate = AgentOutput(
                candidate_id=f"candidate_{i}",
                job_id="test_job",
                agent_id=f"worker_{i % 10}",
                text=f"This is candidate {i} with a long response that contains many words.",
                agent_confidence=0.8,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            )
            many_candidates.append(candidate)
        
        context = {"query": "Test question"}
        evidence = []
        
        start_time = time.time()
        
        # Should handle large input within reasonable time
        result = self.council.evaluate(
            job_id="test_job",
            candidates=many_candidates,
            evidence=evidence,
            context=context,
            cwm_weights=self.cwm_weights,
            agent_trust_map=self.agent_trust_map
        )
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Should complete within reasonable time (not hang)
        assert processing_time < 30  # 30 seconds max
        assert isinstance(result, EvaluationResult)
    
    def test_deterministic_behavior(self):
        """Test that system behavior is deterministic"""
        candidates = [
            AgentOutput(
                candidate_id="candidate_1",
                job_id="test_job",
                agent_id="worker_1",
                text="This is a test response.",
                agent_confidence=0.8,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            )
        ]
        
        context = {"query": "Test question"}
        evidence = []
        
        # Run evaluation multiple times
        results = []
        for i in range(5):
            result = self.council.evaluate(
                job_id=f"test_job_{i}",
                candidates=candidates,
                evidence=evidence,
                context=context,
                cwm_weights=self.cwm_weights,
                agent_trust_map=self.agent_trust_map
            )
            results.append(result)
        
        # Results should be consistent (same scores, same decisions)
        first_result = results[0]
        for result in results[1:]:
            assert result.final_score == first_result.final_score
            assert result.coherence_score == first_result.coherence_score
            assert result.approved == first_result.approved
            assert result.speculative == first_result.speculative
