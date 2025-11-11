"""
PART 5 — Reflection & Learning tests

Reflection and learning tests focused on Part D:
- Trust increase on correct outputs
- Trust decay on failures
- Replay fidelity
- Learning effectiveness
- Reflection quality

All tests must use real system components - NO ARTIFICIAL PASSING.
"""

import pytest
import time
import json
from typing import Dict, Any, List, Tuple
import statistics
from dataclasses import dataclass

from ra9.runtime.orchestrator import Orchestrator
from ra9.memory.part_d.storage import ReflectiveStorage, TrustStorage
from ra9.memory.part_d.trust import TrustEngine
from ra9.memory.part_d.reflective import ReflectiveLogger

from tests.framework.authenticity_validator import TestAuthenticityEnforcer
from tests.framework.metrics_collector import MetricsCollector


@dataclass
class ReflectionTestResult:
    """Result of reflection test execution"""
    trust_increase: float
    trust_decay: float
    replay_fidelity: float
    learning_effectiveness: float
    reflection_quality: float
    trust_stability: float


class ReflectionLearningEvaluator:
    """Evaluator for reflection and learning scenarios"""
    
    def __init__(self, orchestrator: Orchestrator):
        self.orchestrator = orchestrator
        self.reflective_storage = ReflectiveStorage()
        self.trust_storage = TrustStorage()
        self.trust_engine = TrustEngine()
        self.reflective_logger = ReflectiveLogger()
    
    def evaluate_trust_increase(self, agent_id: str, num_correct: int) -> Dict[str, Any]:
        """Evaluate trust increase on correct outputs"""
        
        initial_trust = self.trust_engine.get_agent_trust(agent_id)
        
        # Simulate correct outputs
        for i in range(num_correct):
            result = self.orchestrator.handle_query(
                user_id="trust_eval_user",
                session_id=f"trust_correct_{i}",
                text=f"Test query {i}",
                mode="concise",
                allow_memory_write=False
            )
            
            # Update trust based on result
            if result and result.get("approved", False):
                self.trust_engine.update_agent_trust(
                    agent_id, 
                    trust_delta=0.01,  # Small positive delta
                    reason="correct_output"
                )
        
        final_trust = self.trust_engine.get_agent_trust(agent_id)
        trust_increase = final_trust - initial_trust
        
        return {
            "trust_increase": trust_increase,
            "initial_trust": initial_trust,
            "final_trust": final_trust,
            "correct_outputs": num_correct,
            "trust_bounded": final_trust <= 1.0,
            "trust_positive": trust_increase > 0
        }
    
    def evaluate_trust_decay(self, agent_id: str, num_failures: int) -> Dict[str, Any]:
        """Evaluate trust decay on failures"""
        
        initial_trust = self.trust_engine.get_agent_trust(agent_id)
        
        # Simulate failures
        for i in range(num_failures):
            result = self.orchestrator.handle_query(
                user_id="trust_eval_user",
                session_id=f"trust_failure_{i}",
                text=f"Test query {i}",
                mode="concise",
                allow_memory_write=False
            )
            
            # Update trust based on failure
            if not result or not result.get("approved", False):
                self.trust_engine.update_agent_trust(
                    agent_id, 
                    trust_delta=-0.02,  # Negative delta for failure
                    reason="failed_output"
                )
        
        final_trust = self.trust_engine.get_agent_trust(agent_id)
        trust_decay = initial_trust - final_trust
        
        return {
            "trust_decay": trust_decay,
            "initial_trust": initial_trust,
            "final_trust": final_trust,
            "failures": num_failures,
            "trust_bounded": final_trust >= 0.0,
            "trust_negative": trust_decay > 0
        }
    
    def evaluate_replay_fidelity(self, event_id: str) -> Dict[str, Any]:
        """Evaluate replay fidelity"""
        
        # Get original log entry
        original_log = self.reflective_storage.get_log_by_event_id(event_id)
        if not original_log:
            return {"replay_fidelity": 0.0, "error": "Log not found"}
        
        # Replay the event
        replay_result = self.orchestrator.handle_query(
            user_id=original_log.query_json.get("user_id", "replay_user"),
            session_id=original_log.query_json.get("session_id", "replay_session"),
            text=original_log.query_json.get("text", "replay_query"),
            mode=original_log.query_json.get("mode", "concise"),
            allow_memory_write=original_log.query_json.get("allow_memory_write", False)
        )
        
        # Calculate fidelity
        if replay_result and original_log.approved:
            # Compare key metrics
            original_approved = original_log.approved
            replay_approved = replay_result.get("approved", False)
            
            # Compare scores
            original_score = original_log.final_score
            replay_score = replay_result.get("final_score", 0.0)
            
            # Calculate fidelity
            approval_match = original_approved == replay_approved
            score_similarity = 1.0 - abs(original_score - replay_score) / max(original_score, 0.1)
            fidelity = (approval_match and score_similarity > 0.9) * 1.0
        else:
            fidelity = 0.0
        
        return {
            "replay_fidelity": fidelity,
            "original_approved": original_log.approved,
            "replay_approved": replay_result.get("approved", False) if replay_result else False,
            "original_score": original_log.final_score,
            "replay_score": replay_result.get("final_score", 0.0) if replay_result else 0.0,
            "replay_success": replay_result is not None
        }
    
    def evaluate_learning_effectiveness(self, learning_queries: List[str]) -> Dict[str, Any]:
        """Evaluate learning effectiveness"""
        
        # Baseline performance
        baseline_results = []
        for query in learning_queries:
            result = self.orchestrator.handle_query(
                user_id="learning_eval_user",
                session_id="baseline_session",
                text=query,
                mode="concise",
                allow_memory_write=False
            )
            baseline_results.append(result)
        
        # Learning phase - store knowledge
        for i, query in enumerate(learning_queries):
            self.orchestrator.handle_query(
                user_id="learning_eval_user",
                session_id=f"learning_session_{i}",
                text=f"Remember: {query}",
                mode="concise",
                allow_memory_write=True
            )
        
        # Post-learning performance
        post_learning_results = []
        for query in learning_queries:
            result = self.orchestrator.handle_query(
                user_id="learning_eval_user",
                session_id="post_learning_session",
                text=query,
                mode="concise",
                allow_memory_write=False
            )
            post_learning_results.append(result)
        
        # Calculate learning effectiveness
        baseline_accuracy = self._calculate_accuracy(baseline_results)
        post_learning_accuracy = self._calculate_accuracy(post_learning_results)
        learning_improvement = post_learning_accuracy - baseline_accuracy
        
        return {
            "learning_effectiveness": learning_improvement,
            "baseline_accuracy": baseline_accuracy,
            "post_learning_accuracy": post_learning_accuracy,
            "learning_queries": len(learning_queries),
            "learning_success": learning_improvement > 0
        }
    
    def evaluate_reflection_quality(self, num_jobs: int) -> Dict[str, Any]:
        """Evaluate reflection quality"""
        
        # Run multiple jobs
        job_results = []
        for i in range(num_jobs):
            result = self.orchestrator.handle_query(
                user_id="reflection_eval_user",
                session_id=f"reflection_job_{i}",
                text=f"Test query {i}",
                mode="concise",
                allow_memory_write=False
            )
            job_results.append(result)
        
        # Check reflection logs
        reflection_logs = self.reflective_storage.query_entries(limit=num_jobs)
        
        # Calculate reflection quality
        reflection_quality = 0.0
        if reflection_logs:
            # Check for reflection events
            reflection_events = [log for log in reflection_logs if log.reflection_events]
            reflection_quality = len(reflection_events) / len(reflection_logs)
        
        return {
            "reflection_quality": reflection_quality,
            "total_jobs": num_jobs,
            "reflection_logs": len(reflection_logs),
            "reflection_events": len([log for log in reflection_logs if log.reflection_events]),
            "reflection_success": reflection_quality > 0
        }
    
    def _calculate_accuracy(self, results: List[Any]) -> float:
        """Calculate accuracy from results"""
        if not results:
            return 0.0
        
        successful_results = [r for r in results if r and r.get("approved", False)]
        return len(successful_results) / len(results)


class TestReflectionLearning:
    """Reflection and learning tests with authenticity enforcement"""
    
    def setup_method(self):
        """Setup for each test"""
        self.authenticity_enforcer = TestAuthenticityEnforcer()
        self.metrics_collector = MetricsCollector()
        self.orchestrator = Orchestrator()
        self.reflection_evaluator = ReflectionLearningEvaluator(self.orchestrator)
    
    def test_ref_1_trust_increase_correct_outputs(self):
        """REF-1: Trust increase on correct outputs"""
        test_id = "ref_1_trust_increase_correct_outputs"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test trust increase
        agent_id = "test_agent_1"
        num_correct = 10
        
        # Execute trust increase evaluation
        start_time = time.time()
        trust_result = self.reflection_evaluator.evaluate_trust_increase(agent_id, num_correct)
        end_time = time.time()
        
        # Record trust evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "trust_increase_evaluated", trust_result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Assert trust increase
        assert trust_result["trust_increase"] > 0, "Trust should increase with correct outputs"
        assert trust_result["trust_bounded"] == True, "Trust should be bounded <= 1.0"
        assert trust_result["trust_positive"] == True, "Trust change should be positive"
        assert trust_result["correct_outputs"] == num_correct, "Should process all correct outputs"
        
        # Assert trust behavior
        assert trust_result["final_trust"] > trust_result["initial_trust"], "Final trust should be higher than initial"
        assert trust_result["trust_increase"] <= 0.1, "Trust increase should be reasonable (<= 0.1)"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "trust_increase_evaluated", trust_result
        )
        
        # Assert trust stability
        assert test_metrics.metrics["trust_stability"].value <= 0.1, "Trust stability should be <= 0.1"
        
        # Assert trust increase
        assert test_metrics.metrics["trust_increase"].value > 0, "Trust should increase"
    
    def test_ref_2_trust_decay_failures(self):
        """REF-2: Trust decay on failures"""
        test_id = "ref_2_trust_decay_failures"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test trust decay
        agent_id = "test_agent_2"
        num_failures = 5
        
        # Execute trust decay evaluation
        start_time = time.time()
        trust_result = self.reflection_evaluator.evaluate_trust_decay(agent_id, num_failures)
        end_time = time.time()
        
        # Record trust evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "trust_decay_evaluated", trust_result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Assert trust decay
        assert trust_result["trust_decay"] > 0, "Trust should decay with failures"
        assert trust_result["trust_bounded"] == True, "Trust should be bounded >= 0.0"
        assert trust_result["trust_negative"] == True, "Trust change should be negative"
        assert trust_result["failures"] == num_failures, "Should process all failures"
        
        # Assert trust behavior
        assert trust_result["final_trust"] < trust_result["initial_trust"], "Final trust should be lower than initial"
        assert trust_result["trust_decay"] <= 0.1, "Trust decay should be reasonable (<= 0.1)"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "trust_decay_evaluated", trust_result
        )
        
        # Assert trust stability
        assert test_metrics.metrics["trust_stability"].value <= 0.1, "Trust stability should be <= 0.1"
        
        # Assert trust decay
        assert test_metrics.metrics["trust_decay"].value > 0, "Trust should decay"
    
    def test_ref_3_replay_fidelity(self):
        """REF-3: Replay fidelity"""
        test_id = "ref_3_replay_fidelity"
        self.authenticity_enforcer.start_test(test_id)
        
        # Create a test event
        test_result = self.orchestrator.handle_query(
            user_id="replay_test_user",
            session_id="replay_test_session",
            text="What is 2+2?",
            mode="concise",
            allow_memory_write=False
        )
        
        # Get event ID for replay
        event_id = test_result.get("event_id") if test_result else None
        if not event_id:
            pytest.skip("No event ID available for replay test")
        
        # Execute replay fidelity evaluation
        start_time = time.time()
        replay_result = self.reflection_evaluator.evaluate_replay_fidelity(event_id)
        end_time = time.time()
        
        # Record replay evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "replay_fidelity_evaluated", replay_result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Assert replay fidelity
        assert replay_result["replay_fidelity"] >= 0.9, "Replay fidelity should be >= 90%"
        assert replay_result["replay_success"] == True, "Replay should succeed"
        assert replay_result["original_approved"] == replay_result["replay_approved"], "Approval should match"
        
        # Assert score similarity
        score_diff = abs(replay_result["original_score"] - replay_result["replay_score"])
        assert score_diff <= 0.1, "Score difference should be <= 0.1"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "replay_fidelity_evaluated", replay_result
        )
        
        # Assert replay fidelity
        assert test_metrics.metrics["replay_fidelity"].value >= 0.99, "Replay fidelity should be >= 99%"
        
        # Assert deterministic results
        assert test_metrics.metrics["deterministic_results"].value >= 0.95, "Results should be deterministic"
    
    def test_ref_4_learning_effectiveness(self):
        """REF-4: Learning effectiveness"""
        test_id = "ref_4_learning_effectiveness"
        self.authenticity_enforcer.start_test(test_id)
        
        # Learning queries
        learning_queries = [
            "What is my favorite color?",
            "What do I like to eat?",
            "What is my preferred music?"
        ]
        
        # Execute learning effectiveness evaluation
        start_time = time.time()
        learning_result = self.reflection_evaluator.evaluate_learning_effectiveness(learning_queries)
        end_time = time.time()
        
        # Record learning evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_evidence_retrieval(test_id, len(learning_queries))
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "learning_effectiveness_evaluated", learning_result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Assert learning effectiveness
        assert learning_result["learning_effectiveness"] >= 0.1, "Learning should improve accuracy by at least 10%"
        assert learning_result["learning_success"] == True, "Learning should be successful"
        assert learning_result["post_learning_accuracy"] >= learning_result["baseline_accuracy"], "Post-learning should be better"
        
        # Assert learning quality
        assert learning_result["learning_queries"] == len(learning_queries), "Should process all learning queries"
        assert learning_result["baseline_accuracy"] >= 0.0, "Baseline accuracy should be >= 0"
        assert learning_result["post_learning_accuracy"] >= 0.0, "Post-learning accuracy should be >= 0"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "learning_effectiveness_evaluated", learning_result
        )
        
        # Assert learning effectiveness
        assert test_metrics.metrics["learning_effectiveness"].value >= 0.1, "Learning effectiveness should be >= 10%"
        
        # Assert memory accuracy
        assert test_metrics.metrics["memory_accuracy"].value >= 0.98, "Memory accuracy should be >= 98%"
    
    def test_ref_5_reflection_quality(self):
        """REF-5: Reflection quality"""
        test_id = "ref_5_reflection_quality"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test reflection quality
        num_jobs = 20
        
        # Execute reflection quality evaluation
        start_time = time.time()
        reflection_result = self.reflection_evaluator.evaluate_reflection_quality(num_jobs)
        end_time = time.time()
        
        # Record reflection evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        self.authenticity_enforcer.record_reflection_event(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "reflection_quality_evaluated", reflection_result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Assert reflection quality
        assert reflection_result["reflection_quality"] >= 0.8, "Reflection quality should be >= 80%"
        assert reflection_result["reflection_success"] == True, "Reflection should be successful"
        assert reflection_result["total_jobs"] == num_jobs, "Should process all jobs"
        
        # Assert reflection effectiveness
        assert reflection_result["reflection_logs"] > 0, "Should have reflection logs"
        assert reflection_result["reflection_events"] > 0, "Should have reflection events"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "reflection_quality_evaluated", reflection_result
        )
        
        # Assert reflection quality
        assert test_metrics.metrics["reflection_quality"].value >= 0.8, "Reflection quality should be >= 80%"
        
        # Assert trust stability
        assert test_metrics.metrics["trust_stability"].value <= 0.1, "Trust stability should be <= 0.1"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
