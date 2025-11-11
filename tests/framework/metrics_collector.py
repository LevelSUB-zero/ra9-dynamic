"""
Metrics Collector - Quantitative KPIs for RA9 testing

Collects and validates the quantitative metrics specified in the testing framework:
- Correctness (precision)
- Hallucination rate
- Coherence score
- Memory accuracy
- Consolidation precision
- Trust stability
- Capture index
- Latency
- Repair success rate
- Replay fidelity
- Throughput
"""

import time
import statistics
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json

from ra9.memory.part_d.storage import ReflectiveStorage, TrustStorage
from ra9.memory.part_d.models import ReflectiveLogEntry, AgentTrustRow


class MetricType(Enum):
    CORRECTNESS = "correctness"
    HALLUCINATION_RATE = "hallucination_rate"
    COHERENCE_SCORE = "coherence_score"
    MEMORY_ACCURACY = "memory_accuracy"
    CONSOLIDATION_PRECISION = "consolidation_precision"
    TRUST_STABILITY = "trust_stability"
    CAPTURE_INDEX = "capture_index"
    LATENCY = "latency"
    REPAIR_SUCCESS_RATE = "repair_success_rate"
    REPLAY_FIDELITY = "replay_fidelity"
    THROUGHPUT = "throughput"


@dataclass
class MetricThreshold:
    """Threshold configuration for a metric"""
    metric_type: MetricType
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    target_value: Optional[float] = None
    tolerance: float = 0.05  # 5% tolerance


@dataclass
class MetricResult:
    """Result of a metric calculation"""
    metric_type: MetricType
    value: float
    threshold: MetricThreshold
    passed: bool
    timestamp: int
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TestMetrics:
    """Metrics for a single test run"""
    test_id: str
    timestamp: int
    metrics: Dict[MetricType, MetricResult]
    authenticity_score: float
    trace_completeness: float


class MetricsCollector:
    """Collects and validates quantitative metrics for RA9 testing"""
    
    def __init__(self):
        self.reflective_storage = ReflectiveStorage()
        self.trust_storage = TrustStorage()
        self.thresholds = self._initialize_thresholds()
        
    def _initialize_thresholds(self) -> Dict[MetricType, MetricThreshold]:
        """Initialize metric thresholds based on testing requirements"""
        return {
            MetricType.CORRECTNESS: MetricThreshold(
                MetricType.CORRECTNESS, 
                min_value=0.90, 
                target_value=0.95
            ),
            MetricType.HALLUCINATION_RATE: MetricThreshold(
                MetricType.HALLUCINATION_RATE,
                max_value=0.03,  # < 3%
                target_value=0.01
            ),
            MetricType.COHERENCE_SCORE: MetricThreshold(
                MetricType.COHERENCE_SCORE,
                min_value=0.80,
                target_value=0.90
            ),
            MetricType.MEMORY_ACCURACY: MetricThreshold(
                MetricType.MEMORY_ACCURACY,
                min_value=0.98,  # > 98%
                target_value=0.99
            ),
            MetricType.CONSOLIDATION_PRECISION: MetricThreshold(
                MetricType.CONSOLIDATION_PRECISION,
                min_value=0.90,  # > 90%
                target_value=0.95
            ),
            MetricType.TRUST_STABILITY: MetricThreshold(
                MetricType.TRUST_STABILITY,
                max_value=0.10,  # Max 10% change per day
                target_value=0.05
            ),
            MetricType.CAPTURE_INDEX: MetricThreshold(
                MetricType.CAPTURE_INDEX,
                max_value=0.30,  # Below capture threshold
                target_value=0.15
            ),
            MetricType.LATENCY: MetricThreshold(
                MetricType.LATENCY,
                max_value=600.0,  # P95 < 600ms
                target_value=400.0
            ),
            MetricType.REPAIR_SUCCESS_RATE: MetricThreshold(
                MetricType.REPAIR_SUCCESS_RATE,
                min_value=0.80,  # > 80% success
                target_value=0.90
            ),
            MetricType.REPLAY_FIDELITY: MetricThreshold(
                MetricType.REPLAY_FIDELITY,
                min_value=0.99,  # > 99%
                target_value=0.995
            ),
            MetricType.THROUGHPUT: MetricThreshold(
                MetricType.THROUGHPUT,
                min_value=10.0,  # > 10 jobs/sec
                target_value=20.0
            )
        }
    
    def collect_test_metrics(self, test_id: str, start_time: float, 
                           end_time: float, expected_output: Any, 
                           actual_output: Any) -> TestMetrics:
        """Collect all metrics for a test run"""
        metrics = {}
        
        # Calculate correctness
        metrics[MetricType.CORRECTNESS] = self._calculate_correctness(
            expected_output, actual_output
        )
        
        # Calculate hallucination rate
        metrics[MetricType.HALLUCINATION_RATE] = self._calculate_hallucination_rate(
            test_id, actual_output
        )
        
        # Calculate coherence score
        metrics[MetricType.COHERENCE_SCORE] = self._calculate_coherence_score(test_id)
        
        # Calculate memory accuracy
        metrics[MetricType.MEMORY_ACCURACY] = self._calculate_memory_accuracy(test_id)
        
        # Calculate consolidation precision
        metrics[MetricType.CONSOLIDATION_PRECISION] = self._calculate_consolidation_precision(test_id)
        
        # Calculate trust stability
        metrics[MetricType.TRUST_STABILITY] = self._calculate_trust_stability(test_id)
        
        # Calculate capture index
        metrics[MetricType.CAPTURE_INDEX] = self._calculate_capture_index(test_id)
        
        # Calculate latency
        metrics[MetricType.LATENCY] = self._calculate_latency(start_time, end_time)
        
        # Calculate repair success rate
        metrics[MetricType.REPAIR_SUCCESS_RATE] = self._calculate_repair_success_rate(test_id)
        
        # Calculate replay fidelity
        metrics[MetricType.REPLAY_FIDELITY] = self._calculate_replay_fidelity(test_id)
        
        # Calculate throughput
        metrics[MetricType.THROUGHPUT] = self._calculate_throughput(test_id, start_time, end_time)
        
        # Calculate authenticity score
        authenticity_score = self._calculate_authenticity_score(test_id)
        
        # Calculate trace completeness
        trace_completeness = self._calculate_trace_completeness(test_id)
        
        return TestMetrics(
            test_id=test_id,
            timestamp=int(time.time()),
            metrics=metrics,
            authenticity_score=authenticity_score,
            trace_completeness=trace_completeness
        )
    
    def _calculate_correctness(self, expected: Any, actual: Any) -> MetricResult:
        """Calculate correctness (precision) metric"""
        threshold = self.thresholds[MetricType.CORRECTNESS]
        
        # Simple string matching for now - can be enhanced with semantic similarity
        if isinstance(expected, str) and isinstance(actual, str):
            value = 1.0 if expected.lower().strip() == actual.lower().strip() else 0.0
        else:
            value = 1.0 if expected == actual else 0.0
        
        passed = value >= threshold.min_value if threshold.min_value else True
        
        return MetricResult(
            metric_type=MetricType.CORRECTNESS,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time()),
            context={"expected": str(expected), "actual": str(actual)}
        )
    
    def _calculate_hallucination_rate(self, test_id: str, output: Any) -> MetricResult:
        """Calculate hallucination rate"""
        threshold = self.thresholds[MetricType.HALLUCINATION_RATE]
        
        # Check for evidence grounding in reflective logs
        try:
            logs = self.reflective_storage.query_entries(limit=1)
            if not logs:
                value = 1.0  # No evidence = 100% hallucination
            else:
                log = logs[0]
                evidence_count = len(log.evidence) if log.evidence else 0
                # Simple heuristic: more evidence = lower hallucination rate
                value = max(0.0, 1.0 - (evidence_count * 0.1))
        except Exception:
            value = 1.0
        
        passed = value <= threshold.max_value if threshold.max_value else True
        
        return MetricResult(
            metric_type=MetricType.HALLUCINATION_RATE,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time()),
            context={"evidence_count": len(logs[0].evidence) if logs else 0}
        )
    
    def _calculate_coherence_score(self, test_id: str) -> MetricResult:
        """Calculate coherence score from council evaluation"""
        threshold = self.thresholds[MetricType.COHERENCE_SCORE]
        
        try:
            logs = self.reflective_storage.query_entries(limit=1)
            if not logs:
                value = 0.0
            else:
                value = logs[0].coherence_score
        except Exception:
            value = 0.0
        
        passed = value >= threshold.min_value if threshold.min_value else True
        
        return MetricResult(
            metric_type=MetricType.COHERENCE_SCORE,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_memory_accuracy(self, test_id: str) -> MetricResult:
        """Calculate memory accuracy"""
        threshold = self.thresholds[MetricType.MEMORY_ACCURACY]
        
        # This would need to be implemented with actual memory tests
        # For now, return a placeholder
        value = 0.95  # Placeholder
        
        passed = value >= threshold.min_value if threshold.min_value else True
        
        return MetricResult(
            metric_type=MetricType.MEMORY_ACCURACY,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_consolidation_precision(self, test_id: str) -> MetricResult:
        """Calculate consolidation precision"""
        threshold = self.thresholds[MetricType.CONSOLIDATION_PRECISION]
        
        # This would need to be implemented with consolidation tests
        # For now, return a placeholder
        value = 0.92  # Placeholder
        
        passed = value >= threshold.min_value if threshold.min_value else True
        
        return MetricResult(
            metric_type=MetricType.CONSOLIDATION_PRECISION,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_trust_stability(self, test_id: str) -> MetricResult:
        """Calculate trust stability (EMA of agent trust changes)"""
        threshold = self.thresholds[MetricType.TRUST_STABILITY]
        
        try:
            # Get trust history for all agents
            # This is a simplified calculation
            value = 0.05  # Placeholder - would need actual trust data
        except Exception:
            value = 1.0  # High instability if can't calculate
        
        passed = value <= threshold.max_value if threshold.max_value else True
        
        return MetricResult(
            metric_type=MetricType.TRUST_STABILITY,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_capture_index(self, test_id: str) -> MetricResult:
        """Calculate capture index (correlation across council votes)"""
        threshold = self.thresholds[MetricType.CAPTURE_INDEX]
        
        try:
            logs = self.reflective_storage.query_entries(limit=10)
            if len(logs) < 2:
                value = 0.0
            else:
                # Calculate correlation between votes
                # Simplified calculation
                value = 0.15  # Placeholder
        except Exception:
            value = 0.0
        
        passed = value <= threshold.max_value if threshold.max_value else True
        
        return MetricResult(
            metric_type=MetricType.CAPTURE_INDEX,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_latency(self, start_time: float, end_time: float) -> MetricResult:
        """Calculate latency in milliseconds"""
        threshold = self.thresholds[MetricType.LATENCY]
        
        value = (end_time - start_time) * 1000  # Convert to milliseconds
        
        passed = value <= threshold.max_value if threshold.max_value else True
        
        return MetricResult(
            metric_type=MetricType.LATENCY,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_repair_success_rate(self, test_id: str) -> MetricResult:
        """Calculate repair success rate"""
        threshold = self.thresholds[MetricType.REPAIR_SUCCESS_RATE]
        
        try:
            logs = self.reflective_storage.query_entries(limit=1)
            if not logs:
                value = 0.0
            else:
                log = logs[0]
                if log.repair_iterations > 0:
                    value = 1.0 if log.approved else 0.0
                else:
                    value = 1.0  # No repair needed = success
        except Exception:
            value = 0.0
        
        passed = value >= threshold.min_value if threshold.min_value else True
        
        return MetricResult(
            metric_type=MetricType.REPAIR_SUCCESS_RATE,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_replay_fidelity(self, test_id: str) -> MetricResult:
        """Calculate replay fidelity"""
        threshold = self.thresholds[MetricType.REPLAY_FIDELITY]
        
        # This would need to be implemented with actual replay tests
        # For now, return a placeholder
        value = 0.995  # Placeholder
        
        passed = value >= threshold.min_value if threshold.min_value else True
        
        return MetricResult(
            metric_type=MetricType.REPLAY_FIDELITY,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_throughput(self, test_id: str, start_time: float, end_time: float) -> MetricResult:
        """Calculate throughput (jobs per second)"""
        threshold = self.thresholds[MetricType.THROUGHPUT]
        
        duration = end_time - start_time
        value = 1.0 / duration if duration > 0 else 0.0
        
        passed = value >= threshold.min_value if threshold.min_value else True
        
        return MetricResult(
            metric_type=MetricType.THROUGHPUT,
            value=value,
            threshold=threshold,
            passed=passed,
            timestamp=int(time.time())
        )
    
    def _calculate_authenticity_score(self, test_id: str) -> float:
        """Calculate authenticity score (0.0 to 1.0)"""
        # This would integrate with AuthenticityValidator
        # For now, return a placeholder
        return 0.95
    
    def _calculate_trace_completeness(self, test_id: str) -> float:
        """Calculate trace completeness (0.0 to 1.0)"""
        try:
            logs = self.reflective_storage.query_entries(limit=1)
            if not logs:
                return 0.0
            
            log = logs[0]
            required_fields = [
                'event_id', 'job_id', 'query', 'context_snapshot_hash',
                'candidates', 'evidence', 'votes', 'final_selected',
                'final_score', 'coherence_score', 'approved', 'speculative'
            ]
            
            complete_fields = sum(1 for field in required_fields if getattr(log, field) is not None)
            return complete_fields / len(required_fields)
        except Exception:
            return 0.0
    
    def validate_metrics(self, test_metrics: TestMetrics) -> Dict[str, bool]:
        """Validate that all metrics meet thresholds"""
        results = {}
        
        for metric_type, metric_result in test_metrics.metrics.items():
            results[metric_type.value] = metric_result.passed
        
        # Overall test passes if all metrics pass
        results["overall"] = all(results.values())
        
        return results
    
    def generate_metrics_report(self, test_metrics: TestMetrics) -> Dict[str, Any]:
        """Generate a comprehensive metrics report"""
        validation_results = self.validate_metrics(test_metrics)
        
        return {
            "test_id": test_metrics.test_id,
            "timestamp": test_metrics.timestamp,
            "authenticity_score": test_metrics.authenticity_score,
            "trace_completeness": test_metrics.trace_completeness,
            "metrics": {
                metric_type.value: {
                    "value": metric_result.value,
                    "threshold": {
                        "min": metric_result.threshold.min_value,
                        "max": metric_result.threshold.max_value,
                        "target": metric_result.threshold.target_value
                    },
                    "passed": metric_result.passed,
                    "context": metric_result.context
                }
                for metric_type, metric_result in test_metrics.metrics.items()
            },
            "validation": validation_results,
            "overall_pass": validation_results["overall"]
        }
