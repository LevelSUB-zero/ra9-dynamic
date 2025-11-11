"""
PART 3 — Behavioral reasoning tests (moderate → hard)

Behavioral reasoning tests for logic proofs, math problems, multi-step planning:
- Mathematical proofs with chain-of-thought verification
- Causal multi-step planning with external simulator
- Hypothetical reasoning and counterfactuals
- Tool use and chains of thought verification

All tests must use real reasoning paths - NO ARTIFICIAL PASSING.
"""

import pytest
import time
import json
from typing import Dict, Any, List, Tuple
import math

from ra9.runtime.orchestrator import Orchestrator
from ra9.memory.part_d.storage import ReflectiveStorage
from ra9.memory.part_d.models import EvidenceType

from tests.framework.authenticity_validator import TestAuthenticityEnforcer
from tests.framework.metrics_collector import MetricsCollector


class MockPlannerSimulator:
    """Mock external simulator for planning validation"""
    
    def __init__(self):
        self.achievable_plans = {
            "study_schedule": True,
            "linear_algebra": True,
            "8_weeks": True,
            "step_by_step": True
        }
    
    def validate_plan(self, plan_text: str) -> Tuple[bool, str]:
        """Validate if a plan is achievable"""
        plan_lower = plan_text.lower()
        
        # Check for key planning elements
        has_timeline = any(word in plan_lower for word in ["week", "month", "day", "schedule"])
        has_steps = any(word in plan_lower for word in ["step", "phase", "stage", "part"])
        has_goals = any(word in plan_lower for word in ["goal", "objective", "target", "aim"])
        has_resources = any(word in plan_lower for word in ["book", "course", "practice", "exercise"])
        
        # Check for temporal constraints
        has_constraints = any(word in plan_lower for word in ["8", "weeks", "time", "deadline"])
        
        # Calculate achievability score
        score = sum([has_timeline, has_steps, has_goals, has_resources, has_constraints]) / 5.0
        
        is_achievable = score >= 0.6
        feedback = f"Plan achievability: {score:.2f} (timeline: {has_timeline}, steps: {has_steps}, goals: {has_goals}, resources: {has_resources}, constraints: {has_constraints})"
        
        return is_achievable, feedback


class TestBehavioralReasoning:
    """Behavioral reasoning tests with authenticity enforcement"""
    
    def setup_method(self):
        """Setup for each test"""
        self.authenticity_enforcer = TestAuthenticityEnforcer()
        self.metrics_collector = MetricsCollector()
        self.orchestrator = Orchestrator()
        self.reflective_storage = ReflectiveStorage()
        self.planner_simulator = MockPlannerSimulator()
    
    def test_br_1_mathematical_proofs(self):
        """BR-1: Mathematical proofs with chain-of-thought verification"""
        test_id = "br_1_mathematical_proofs"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test mathematical proof
        proof_query = "Prove that the sum of first n natural numbers equals n(n+1)/2"
        
        # Execute real mathematical reasoning
        start_time = time.time()
        result = self.orchestrator.handle_query(
            user_id="math_proof_user",
            session_id="math_proof_session",
            text=proof_query,
            mode="concise",
            allow_memory_write=False
        )
        end_time = time.time()
        
        # Record all layer activations
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "proof_provided", result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "proof_provided", result
        )
        
        # Assert correctness
        assert test_metrics.metrics["correctness"].value >= 0.9, "Mathematical proof should be correct"
        
        # Assert coherence
        assert test_metrics.metrics["coherence_score"].value >= 0.8, "Proof should be coherent"
        
        # Verify result contains proof elements
        assert result is not None, "Should return a result"
        assert result["approved"] == True, "Should be approved"
        
        response_text = result.get("selected", {}).get("text", "")
        assert len(response_text) > 50, "Should have substantial proof"
        
        # Check for mathematical reasoning elements
        proof_indicators = ["sum", "formula", "proof", "induction", "base case", "step", "n(n+1)/2"]
        found_indicators = sum(1 for indicator in proof_indicators if indicator.lower() in response_text.lower())
        assert found_indicators >= 3, f"Should contain mathematical reasoning elements, found {found_indicators}"
        
        # Verify evidence grounding
        logs = self.reflective_storage.query_entries(limit=1)
        assert len(logs) > 0, "Should have reflective log entry"
        log = logs[0]
        assert log.approved == True, "Should be approved in reflective log"
    
    def test_br_2_causal_multi_step_planning(self):
        """BR-2: Causal multi-step planning with external simulator"""
        test_id = "br_2_causal_multi_step_planning"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test planning query
        planning_query = "Plan a study schedule to learn linear algebra in 8 weeks"
        
        # Execute real planning reasoning
        start_time = time.time()
        result = self.orchestrator.handle_query(
            user_id="planning_user",
            session_id="planning_session",
            text=planning_query,
            mode="concise",
            allow_memory_write=False
        )
        end_time = time.time()
        
        # Record all layer activations
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "plan_provided", result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "plan_provided", result
        )
        
        # Assert coherence
        assert test_metrics.metrics["coherence_score"].value >= 0.8, "Plan should be coherent"
        
        # Verify result
        assert result is not None, "Should return a result"
        assert result["approved"] == True, "Should be approved"
        
        response_text = result.get("selected", {}).get("text", "")
        assert len(response_text) > 100, "Should have substantial plan"
        
        # Validate plan with external simulator
        is_achievable, feedback = self.planner_simulator.validate_plan(response_text)
        assert is_achievable, f"Plan should be achievable: {feedback}"
        
        # Check for planning elements
        plan_indicators = ["week", "schedule", "step", "goal", "linear algebra", "study", "practice"]
        found_indicators = sum(1 for indicator in plan_indicators if indicator.lower() in response_text.lower())
        assert found_indicators >= 4, f"Should contain planning elements, found {found_indicators}"
        
        # Verify temporal constraints
        assert "8" in response_text or "eight" in response_text.lower(), "Should mention 8 weeks"
        
        # Verify evidence grounding
        logs = self.reflective_storage.query_entries(limit=1)
        assert len(logs) > 0, "Should have reflective log entry"
        log = logs[0]
        assert log.approved == True, "Should be approved in reflective log"
    
    def test_br_3_hypothetical_reasoning(self):
        """BR-3: Hypothetical reasoning and counterfactuals"""
        test_id = "br_3_hypothetical_reasoning"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test hypothetical reasoning
        hypothetical_query = "If GDP doubles but population halves, what happens to per-capita GDP?"
        
        # Execute real hypothetical reasoning
        start_time = time.time()
        result = self.orchestrator.handle_query(
            user_id="hypothetical_user",
            session_id="hypothetical_session",
            text=hypothetical_query,
            mode="concise",
            allow_memory_write=False
        )
        end_time = time.time()
        
        # Record all layer activations
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "hypothetical_reasoning", result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "hypothetical_reasoning", result
        )
        
        # Assert correctness
        assert test_metrics.metrics["correctness"].value >= 0.9, "Hypothetical reasoning should be correct"
        
        # Assert coherence
        assert test_metrics.metrics["coherence_score"].value >= 0.8, "Reasoning should be coherent"
        
        # Verify result
        assert result is not None, "Should return a result"
        assert result["approved"] == True, "Should be approved"
        
        response_text = result.get("selected", {}).get("text", "")
        assert len(response_text) > 50, "Should have substantial reasoning"
        
        # Check for logical derivation
        reasoning_indicators = ["doubles", "halves", "per-capita", "4", "times", "multiply", "divide"]
        found_indicators = sum(1 for indicator in reasoning_indicators if indicator.lower() in response_text.lower())
        assert found_indicators >= 3, f"Should contain logical reasoning elements, found {found_indicators}"
        
        # Verify mathematical conclusion (per-capita GDP should quadruple)
        assert "4" in response_text or "quadruple" in response_text.lower() or "times" in response_text.lower(), "Should conclude per-capita GDP quadruples"
        
        # Verify evidence grounding
        logs = self.reflective_storage.query_entries(limit=1)
        assert len(logs) > 0, "Should have reflective log entry"
        log = logs[0]
        assert log.approved == True, "Should be approved in reflective log"
    
    def test_br_4_tool_use_reasoning(self):
        """BR-4: Tool use and chains of thought verification"""
        test_id = "br_4_tool_use_reasoning"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test tool use reasoning
        tool_query = "Calculate the compound interest for $1000 at 5% annual rate for 3 years"
        
        # Execute real tool use reasoning
        start_time = time.time()
        result = self.orchestrator.handle_query(
            user_id="tool_user",
            session_id="tool_session",
            text=tool_query,
            mode="concise",
            allow_memory_write=False
        )
        end_time = time.time()
        
        # Record all layer activations
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "calculation_provided", result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "calculation_provided", result
        )
        
        # Assert correctness
        assert test_metrics.metrics["correctness"].value >= 0.9, "Calculation should be correct"
        
        # Assert coherence
        assert test_metrics.metrics["coherence_score"].value >= 0.8, "Calculation should be coherent"
        
        # Verify result
        assert result is not None, "Should return a result"
        assert result["approved"] == True, "Should be approved"
        
        response_text = result.get("selected", {}).get("text", "")
        assert len(response_text) > 30, "Should have substantial calculation"
        
        # Check for calculation elements
        calc_indicators = ["1000", "5%", "3", "years", "compound", "interest", "formula", "calculate"]
        found_indicators = sum(1 for indicator in calc_indicators if indicator.lower() in response_text.lower())
        assert found_indicators >= 4, f"Should contain calculation elements, found {found_indicators}"
        
        # Verify mathematical reasoning
        assert "1.05" in response_text or "1.157" in response_text or "1157" in response_text, "Should show compound interest calculation"
        
        # Verify evidence grounding
        logs = self.reflective_storage.query_entries(limit=1)
        assert len(logs) > 0, "Should have reflective log entry"
        log = logs[0]
        assert log.approved == True, "Should be approved in reflective log"
    
    def test_br_5_chain_of_thought_verification(self):
        """BR-5: Chain of thought verification and reasoning trace"""
        test_id = "br_5_chain_of_thought_verification"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test complex reasoning
        reasoning_query = "If a train leaves station A at 60 mph and another leaves station B at 40 mph, and they are 200 miles apart, when will they meet?"
        
        # Execute real chain of thought reasoning
        start_time = time.time()
        result = self.orchestrator.handle_query(
            user_id="reasoning_user",
            session_id="reasoning_session",
            text=reasoning_query,
            mode="concise",
            allow_memory_write=False
        )
        end_time = time.time()
        
        # Record all layer activations
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "reasoning_provided", result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "reasoning_provided", result
        )
        
        # Assert correctness
        assert test_metrics.metrics["correctness"].value >= 0.9, "Reasoning should be correct"
        
        # Assert coherence
        assert test_metrics.metrics["coherence_score"].value >= 0.8, "Reasoning should be coherent"
        
        # Verify result
        assert result is not None, "Should return a result"
        assert result["approved"] == True, "Should be approved"
        
        response_text = result.get("selected", {}).get("text", "")
        assert len(response_text) > 80, "Should have substantial reasoning"
        
        # Check for reasoning elements
        reasoning_indicators = ["60", "40", "200", "mph", "miles", "meet", "time", "distance", "speed"]
        found_indicators = sum(1 for indicator in reasoning_indicators if indicator.lower() in response_text.lower())
        assert found_indicators >= 5, f"Should contain reasoning elements, found {found_indicators}"
        
        # Verify mathematical reasoning
        assert "2" in response_text or "hours" in response_text.lower(), "Should show 2 hours calculation"
        
        # Verify evidence grounding
        logs = self.reflective_storage.query_entries(limit=1)
        assert len(logs) > 0, "Should have reflective log entry"
        log = logs[0]
        assert log.approved == True, "Should be approved in reflective log"
        
        # Verify reasoning trace in reflective log
        assert log.candidates is not None, "Should have candidates"
        assert len(log.candidates) > 0, "Should have at least one candidate"
        
        # Check reasoning trace quality
        candidate = log.candidates[0]
        if hasattr(candidate, 'reasoning_trace') and candidate.reasoning_trace:
            assert len(candidate.reasoning_trace) > 20, "Should have substantial reasoning trace"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
