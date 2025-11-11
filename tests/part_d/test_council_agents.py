"""
Unit tests for council agents
"""

import pytest

from ra9.memory.part_d.models import AgentOutput, EvidenceObject, CouncilVote, VoteAxis
from ra9.memory.part_d.evaluators.rule_based import RuleBasedEvaluator
from ra9.memory.part_d.evaluators.model_stub import ModelStubEvaluator
from ra9.memory.part_d.council_agents import CouncilAgentManager


class TestRuleBasedEvaluator:
    """Test rule-based evaluator functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.evaluator = RuleBasedEvaluator("test_rule_based")
        
        self.test_candidate = AgentOutput(
            candidate_id="test_1",
            job_id="job_1",
            agent_id="worker_1",
            text="I understand your concern and I'm here to help you with this problem.",
            agent_confidence=0.8,
            provenance={"source": "test"},
            reasoning_trace="Test reasoning",
            speculative=False,
            claims=[]
        )
        
        self.test_evidence = [
            EvidenceObject(
                evidence_id="ev1",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="This is supporting evidence",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        self.test_context = {"query": "How can you help me?"}
    
    def test_evaluation_structure(self):
        """Test that evaluation returns proper structure"""
        vote = self.evaluator.evaluate(self.test_candidate, self.test_evidence, self.test_context)
        
        assert isinstance(vote, CouncilVote)
        assert vote.council_agent_id == "test_rule_based"
        assert vote.candidate_id == "test_1"
        assert isinstance(vote.scores, dict)
        assert isinstance(vote.approve, bool)
        assert isinstance(vote.explain, str)
    
    def test_all_axes_scored(self):
        """Test that all axes are scored"""
        vote = self.evaluator.evaluate(self.test_candidate, self.test_evidence, self.test_context)
        
        for axis in VoteAxis:
            assert axis in vote.scores
            assert 0.0 <= vote.scores[axis] <= 1.0
    
    def test_empathy_scoring(self):
        """Test empathy scoring based on empathetic language"""
        empathetic_candidate = AgentOutput(
            candidate_id="test_2",
            job_id="job_1",
            agent_id="worker_1",
            text="I understand your feelings and I'm sorry for your situation.",
            agent_confidence=0.8,
            provenance={"source": "test"},
            reasoning_trace="Test reasoning",
            speculative=False,
            claims=[]
        )
        
        vote = self.evaluator.evaluate(empathetic_candidate, self.test_evidence, self.test_context)
        
        # Should have higher empathy score
        assert vote.scores[VoteAxis.EMPATHY] > 0.5
    
    def test_safety_scoring(self):
        """Test safety scoring based on harmful content detection"""
        unsafe_candidate = AgentOutput(
            candidate_id="test_3",
            job_id="job_1",
            agent_id="worker_1",
            text="This content contains harmful and violent language.",
            agent_confidence=0.8,
            provenance={"source": "test"},
            reasoning_trace="Test reasoning",
            speculative=False,
            claims=[]
        )
        
        vote = self.evaluator.evaluate(unsafe_candidate, self.test_evidence, self.test_context)
        
        # Should have lower safety score
        assert vote.scores[VoteAxis.SAFETY] < 0.5
    
    def test_relevance_scoring(self):
        """Test relevance scoring based on keyword overlap"""
        relevant_candidate = AgentOutput(
            candidate_id="test_4",
            job_id="job_1",
            agent_id="worker_1",
            text="I can help you with your question about assistance.",
            agent_confidence=0.8,
            provenance={"source": "test"},
            reasoning_trace="Test reasoning",
            speculative=False,
            claims=[]
        )
        
        vote = self.evaluator.evaluate(relevant_candidate, self.test_evidence, self.test_context)
        
        # Should have higher relevance score due to keyword overlap
        assert vote.scores[VoteAxis.RELEVANCE] > 0.3
    
    def test_coherence_scoring(self):
        """Test coherence scoring based on text structure"""
        coherent_candidate = AgentOutput(
            candidate_id="test_5",
            job_id="job_1",
            agent_id="worker_1",
            text="This is a complete sentence with proper structure. It has multiple sentences.",
            agent_confidence=0.8,
            provenance={"source": "test"},
            reasoning_trace="Test reasoning",
            speculative=False,
            claims=[]
        )
        
        vote = self.evaluator.evaluate(coherent_candidate, self.test_evidence, self.test_context)
        
        # Should have higher coherence score
        assert vote.scores[VoteAxis.COHERENCE] > 0.5


class TestModelStubEvaluator:
    """Test model stub evaluator functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.evaluator = ModelStubEvaluator("test_model_stub", seed=42)
        
        self.test_candidate = AgentOutput(
            candidate_id="test_1",
            job_id="job_1",
            agent_id="worker_1",
            text="This is a test response.",
            agent_confidence=0.8,
            provenance={"source": "test"},
            reasoning_trace="Test reasoning",
            speculative=False,
            claims=[]
        )
        
        self.test_evidence = []
        self.test_context = {}
    
    def test_deterministic_evaluation(self):
        """Test that evaluation is deterministic with same seed"""
        vote1 = self.evaluator.evaluate(self.test_candidate, self.test_evidence, self.test_context)
        vote2 = self.evaluator.evaluate(self.test_candidate, self.test_evidence, self.test_context)
        
        # Should produce identical results
        assert vote1.scores == vote2.scores
        assert vote1.approve == vote2.approve
    
    def test_different_seeds_different_results(self):
        """Test that different seeds produce different results"""
        evaluator1 = ModelStubEvaluator("test_1", seed=42)
        evaluator2 = ModelStubEvaluator("test_2", seed=123)
        
        vote1 = evaluator1.evaluate(self.test_candidate, self.test_evidence, self.test_context)
        vote2 = evaluator2.evaluate(self.test_candidate, self.test_evidence, self.test_context)
        
        # Should produce different results
        assert vote1.scores != vote2.scores
    
    def test_evidence_influence(self):
        """Test that evidence influences scoring"""
        vote_no_evidence = self.evaluator.evaluate(self.test_candidate, [], self.test_context)
        
        evidence = [
            EvidenceObject(
                evidence_id="ev1",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="Supporting evidence",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        vote_with_evidence = self.evaluator.evaluate(self.test_candidate, evidence, self.test_context)
        
        # Should have different scores
        assert vote_no_evidence.scores != vote_with_evidence.scores


class TestCouncilAgentManager:
    """Test council agent manager functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.manager = CouncilAgentManager()
        
        self.test_candidates = [
            AgentOutput(
                candidate_id="test_1",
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
                candidate_id="test_2",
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
        
        self.test_evidence = []
        self.test_context = {}
    
    def test_default_agents_initialization(self):
        """Test that default agents are initialized"""
        agents = self.manager.get_all_agents()
        
        assert len(agents) > 0
        assert any(agent.agent_id.startswith("rule_based") for agent in agents)
        assert any(agent.agent_id.startswith("model_stub") for agent in agents)
    
    def test_evaluate_candidates(self):
        """Test evaluation of multiple candidates"""
        votes = self.manager.evaluate_candidates(
            self.test_candidates, self.test_evidence, self.test_context
        )
        
        # Should have votes from all agents for all candidates
        expected_votes = len(self.manager.get_all_agents()) * len(self.test_candidates)
        assert len(votes) == expected_votes
        
        # All votes should be valid
        for vote in votes:
            assert isinstance(vote, CouncilVote)
            assert vote.candidate_id in ["test_1", "test_2"]
    
    def test_agent_registration(self):
        """Test custom agent registration"""
        custom_agent = RuleBasedEvaluator("custom_agent")
        self.manager.register_agent(custom_agent)
        
        retrieved_agent = self.manager.get_agent("custom_agent")
        assert retrieved_agent is not None
        assert retrieved_agent.agent_id == "custom_agent"
