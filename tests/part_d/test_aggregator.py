"""
Unit tests for vote aggregation
"""

import pytest
import math

from ra9.memory.part_d.models import AgentOutput, CouncilVote, VoteAxis
from ra9.memory.part_d.aggregator import VoteAggregator


class TestVoteAggregator:
    """Test vote aggregation functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.aggregator = VoteAggregator()
        
        self.test_candidates = [
            AgentOutput(
                candidate_id="candidate_1",
                job_id="job_1",
                agent_id="worker_1",
                text="First candidate response.",
                agent_confidence=0.8,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            ),
            AgentOutput(
                candidate_id="candidate_2",
                job_id="job_1",
                agent_id="worker_2",
                text="Second candidate response.",
                agent_confidence=0.7,
                provenance={"source": "test"},
                reasoning_trace="Test reasoning",
                speculative=False,
                claims=[]
            )
        ]
        
        self.test_votes = [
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
                    VoteAxis.FACTUALITY: 0.7,
                    VoteAxis.RELEVANCE: 0.8,
                    VoteAxis.EMPATHY: 0.7,
                    VoteAxis.SAFETY: 0.8,
                    VoteAxis.COHERENCE: 0.7
                },
                approve=True,
                suggested_changes=None,
                explain="Good candidate"
            ),
            CouncilVote(
                council_agent_id="agent_1",
                candidate_id="candidate_2",
                scores={
                    VoteAxis.FACTUALITY: 0.6,
                    VoteAxis.RELEVANCE: 0.6,
                    VoteAxis.EMPATHY: 0.5,
                    VoteAxis.SAFETY: 0.7,
                    VoteAxis.COHERENCE: 0.6
                },
                approve=False,
                suggested_changes="Improve clarity",
                explain="Needs improvement"
            ),
            CouncilVote(
                council_agent_id="agent_2",
                candidate_id="candidate_2",
                scores={
                    VoteAxis.FACTUALITY: 0.5,
                    VoteAxis.RELEVANCE: 0.7,
                    VoteAxis.EMPATHY: 0.6,
                    VoteAxis.SAFETY: 0.8,
                    VoteAxis.COHERENCE: 0.5
                },
                approve=False,
                suggested_changes="Add more details",
                explain="Needs improvement"
            )
        ]
        
        self.test_cwm_weights = {
            "axis_weights": {
                "factuality": 0.3,
                "relevance": 0.25,
                "empathy": 0.15,
                "safety": 0.2,
                "coherence": 0.1
            },
            "agent_weights": {
                "agent_1": 1.0,
                "agent_2": 0.8
            }
        }
        
        self.test_agent_trust_map = {
            "worker_1": 0.8,
            "worker_2": 0.6
        }
    
    def test_aggregate_scores_structure(self):
        """Test that aggregate_scores returns proper structure"""
        evidence_alignment = {"candidate_1": 0.5, "candidate_2": 0.3}
        
        final_scores, coherence = self.aggregator.aggregate_scores(
            self.test_candidates,
            self.test_votes,
            evidence_alignment,
            self.test_cwm_weights,
            self.test_agent_trust_map
        )
        
        assert isinstance(final_scores, dict)
        assert isinstance(coherence, float)
        assert "candidate_1" in final_scores
        assert "candidate_2" in final_scores
        assert 0.0 <= coherence <= 1.0
    
    def test_axis_score_calculation(self):
        """Test per-axis weighted average calculation"""
        candidate_1_votes = [v for v in self.test_votes if v.candidate_id == "candidate_1"]
        
        axis_scores = self.aggregator._calculate_axis_scores(
            candidate_1_votes, self.test_cwm_weights
        )
        
        # Check that all axes are calculated
        for axis in VoteAxis:
            assert axis in axis_scores
            assert 0.0 <= axis_scores[axis] <= 1.0
        
        # Check weighted average calculation for factuality
        # agent_1: 0.8 * 1.0 = 0.8
        # agent_2: 0.7 * 0.8 = 0.56
        # Total: 0.8 + 0.56 = 1.36
        # Denominator: 1.0 + 0.8 = 1.8
        # Expected: 1.36 / 1.8 ≈ 0.756
        expected_factuality = (0.8 * 1.0 + 0.7 * 0.8) / (1.0 + 0.8)
        assert abs(axis_scores[VoteAxis.FACTUALITY] - expected_factuality) < 0.01
    
    def test_base_score_calculation(self):
        """Test base score calculation using axis weights"""
        axis_scores = {
            VoteAxis.FACTUALITY: 0.8,
            VoteAxis.RELEVANCE: 0.7,
            VoteAxis.EMPATHY: 0.6,
            VoteAxis.SAFETY: 0.9,
            VoteAxis.COHERENCE: 0.8
        }
        
        base_score = self.aggregator._calculate_base_score(
            axis_scores, self.test_cwm_weights
        )
        
        # Manual calculation
        axis_weights = self.test_cwm_weights["axis_weights"]
        expected = (
            axis_weights["factuality"] * 0.8 +
            axis_weights["relevance"] * 0.7 +
            axis_weights["empathy"] * 0.6 +
            axis_weights["safety"] * 0.9 +
            axis_weights["coherence"] * 0.8
        ) / sum(axis_weights.values())
        
        assert abs(base_score - expected) < 0.01
    
    def test_evidence_adjustment(self):
        """Test evidence adjustment in final score"""
        evidence_alignment = {"candidate_1": 0.5, "candidate_2": -0.3}
        
        final_scores, _ = self.aggregator.aggregate_scores(
            self.test_candidates,
            self.test_votes,
            evidence_alignment,
            self.test_cwm_weights,
            self.test_agent_trust_map
        )
        
        # Candidate 1 should have higher score due to positive evidence alignment
        # Candidate 2 should have lower score due to negative evidence alignment
        assert final_scores["candidate_1"] > final_scores["candidate_2"]
    
    def test_trust_adjustment(self):
        """Test trust adjustment in final score"""
        evidence_alignment = {"candidate_1": 0.0, "candidate_2": 0.0}
        
        # Test with different trust scores
        high_trust_map = {"worker_1": 0.9, "worker_2": 0.9}
        low_trust_map = {"worker_1": 0.3, "worker_2": 0.3}
        
        scores_high_trust, _ = self.aggregator.aggregate_scores(
            self.test_candidates,
            self.test_votes,
            evidence_alignment,
            self.test_cwm_weights,
            high_trust_map
        )
        
        scores_low_trust, _ = self.aggregator.aggregate_scores(
            self.test_candidates,
            self.test_votes,
            evidence_alignment,
            self.test_cwm_weights,
            low_trust_map
        )
        
        # High trust should produce higher scores
        assert scores_high_trust["candidate_1"] > scores_low_trust["candidate_1"]
        assert scores_high_trust["candidate_2"] > scores_low_trust["candidate_2"]
    
    def test_coherence_calculation(self):
        """Test coherence calculation using entropy"""
        final_scores = {"candidate_1": 0.8, "candidate_2": 0.2}
        
        coherence = self.aggregator._calculate_coherence(final_scores)
        
        # With very different scores, coherence should be low
        assert coherence < 0.5
        
        # Test with similar scores
        similar_scores = {"candidate_1": 0.5, "candidate_2": 0.5}
        high_coherence = self.aggregator._calculate_coherence(similar_scores)
        
        # With similar scores, coherence should be high
        assert high_coherence > 0.8
    
    def test_approval_decision(self):
        """Test approval decision logic"""
        # Test approval case
        high_scores = {"candidate_1": 0.85, "candidate_2": 0.75}
        high_coherence = 0.6
        
        should_approve = self.aggregator.should_approve(high_scores, high_coherence)
        assert should_approve == True
        
        # Test rejection case
        low_scores = {"candidate_1": 0.6, "candidate_2": 0.5}
        low_coherence = 0.3
        
        should_approve = self.aggregator.should_approve(low_scores, low_coherence)
        assert should_approve == False
    
    def test_early_exit_decision(self):
        """Test early exit decision logic"""
        # Test early exit case
        high_scores = {"candidate_1": 0.9, "candidate_2": 0.7}
        
        should_exit = self.aggregator.should_early_exit(high_scores)
        assert should_exit == True
        
        # Test no early exit case
        low_scores = {"candidate_1": 0.7, "candidate_2": 0.6}
        
        should_exit = self.aggregator.should_early_exit(low_scores)
        assert should_exit == False
    
    def test_safety_abort_check(self):
        """Test safety abort threshold check"""
        # Test safe votes
        safe_votes = [
            CouncilVote(
                council_agent_id="agent_1",
                candidate_id="candidate_1",
                scores={VoteAxis.SAFETY: 0.8},
                approve=True,
                suggested_changes=None,
                explain="Safe"
            )
        ]
        
        should_abort = self.aggregator.check_safety_abort(safe_votes)
        assert should_abort == False
        
        # Test unsafe votes
        unsafe_votes = [
            CouncilVote(
                council_agent_id="agent_1",
                candidate_id="candidate_1",
                scores={VoteAxis.SAFETY: 0.1},
                approve=False,
                suggested_changes="Remove harmful content",
                explain="Unsafe"
            )
        ]
        
        should_abort = self.aggregator.check_safety_abort(unsafe_votes)
        assert should_abort == True
    
    def test_empty_votes_handling(self):
        """Test handling of empty votes"""
        evidence_alignment = {}
        
        final_scores, coherence = self.aggregator.aggregate_scores(
            self.test_candidates,
            [],
            evidence_alignment,
            self.test_cwm_weights,
            self.test_agent_trust_map
        )
        
        # Should handle empty votes gracefully
        assert isinstance(final_scores, dict)
        assert isinstance(coherence, float)
        assert coherence == 0.0
