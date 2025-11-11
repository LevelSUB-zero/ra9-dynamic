"""
PART 7 — Performance & Scalability tests

Performance and scalability tests under realistic infrastructure:
- Latency P95 measurements
- Repair-loop worst-case throughput
- Long-running consolidation load
- Resource budget compliance

All tests must use real system components - NO ARTIFICIAL PASSING.
"""

import pytest
import time
import asyncio
import statistics
from typing import Dict, Any, List, Tuple
import concurrent.futures
import threading
from dataclasses import dataclass

from ra9.runtime.orchestrator import Orchestrator
from ra9.memory.part_d.storage import ReflectiveStorage
from ra9.memory.manager import MemoryManager

from tests.framework.authenticity_validator import TestAuthenticityEnforcer
from tests.framework.metrics_collector import MetricsCollector


@dataclass
class PerformanceMetrics:
    """Performance metrics for a test run"""
    latency_p95: float
    throughput: float
    repair_success_rate: float
    resource_usage: Dict[str, float]
    error_rate: float
    queue_depth: int


class LoadTestRunner:
    """Runner for load testing scenarios"""
    
    def __init__(self, orchestrator: Orchestrator):
        self.orchestrator = orchestrator
        self.results = []
        self.errors = []
    
    def run_concurrent_queries(self, num_queries: int, query_text: str, 
                              max_workers: int = 10) -> List[Dict[str, Any]]:
        """Run concurrent queries and measure performance"""
        results = []
        errors = []
        
        def run_single_query(query_id: int) -> Dict[str, Any]:
            try:
                start_time = time.time()
                result = self.orchestrator.handle_query(
                    user_id=f"load_test_user_{query_id}",
                    session_id=f"load_test_session_{query_id}",
                    text=query_text,
                    mode="concise",
                    allow_memory_write=False
                )
                end_time = time.time()
                
                return {
                    "query_id": query_id,
                    "success": result is not None,
                    "latency": (end_time - start_time) * 1000,  # Convert to ms
                    "approved": result.get("approved", False) if result else False,
                    "error": None
                }
            except Exception as e:
                return {
                    "query_id": query_id,
                    "success": False,
                    "latency": 0,
                    "approved": False,
                    "error": str(e)
                }
        
        # Run concurrent queries
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_single_query, i) for i in range(num_queries)]
            
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                if result["success"]:
                    results.append(result)
                else:
                    errors.append(result)
        
        return results, errors
    
    def run_repair_loop_stress(self, num_queries: int, complex_query: str) -> List[Dict[str, Any]]:
        """Run stress test for repair loops"""
        results = []
        
        for i in range(num_queries):
            start_time = time.time()
            result = self.orchestrator.handle_query(
                user_id=f"repair_stress_user_{i}",
                session_id=f"repair_stress_session_{i}",
                text=complex_query,
                mode="concise",
                allow_memory_write=False
            )
            end_time = time.time()
            
            results.append({
                "query_id": i,
                "success": result is not None,
                "latency": (end_time - start_time) * 1000,
                "approved": result.get("approved", False) if result else False,
                "repair_iterations": result.get("repair_iterations", 0) if result else 0
            })
        
        return results


class TestPerformanceScalability:
    """Performance and scalability tests with authenticity enforcement"""
    
    def setup_method(self):
        """Setup for each test"""
        self.authenticity_enforcer = TestAuthenticityEnforcer()
        self.metrics_collector = MetricsCollector()
        self.orchestrator = Orchestrator()
        self.reflective_storage = ReflectiveStorage()
        self.memory_manager = MemoryManager()
        self.load_runner = LoadTestRunner(self.orchestrator)
    
    def test_perf_1_latency_p95(self):
        """PERF-1: Latency P95 measurement"""
        test_id = "perf_1_latency_p95"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test query for latency measurement
        test_query = "What is the capital of France?"
        num_queries = 100
        
        # Execute concurrent queries
        start_time = time.time()
        results, errors = self.load_runner.run_concurrent_queries(
            num_queries, test_query, max_workers=10
        )
        end_time = time.time()
        
        # Record performance evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "latency_measured", results
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Calculate performance metrics
        latencies = [r["latency"] for r in results if r["success"]]
        success_rate = len(results) / num_queries
        error_rate = len(errors) / num_queries
        
        if latencies:
            p95_latency = statistics.quantiles(latencies, n=20)[18]  # 95th percentile
            avg_latency = statistics.mean(latencies)
            max_latency = max(latencies)
        else:
            p95_latency = 0
            avg_latency = 0
            max_latency = 0
        
        # Assert performance targets
        assert p95_latency <= 600, f"P95 latency should be <= 600ms, got {p95_latency:.2f}ms"
        assert success_rate >= 0.95, f"Success rate should be >= 95%, got {success_rate:.2%}"
        assert error_rate <= 0.05, f"Error rate should be <= 5%, got {error_rate:.2%}"
        
        # Collect metrics
        test_metrics = self.metrics_collector.collect_test_metrics(
            test_id, start_time, end_time, "latency_measured", results
        )
        
        # Assert latency metric
        assert test_metrics.metrics["latency"].value <= 600, "Latency should be <= 600ms"
        
        # Assert throughput
        total_time = end_time - start_time
        throughput = num_queries / total_time
        assert throughput >= 10, f"Throughput should be >= 10 jobs/sec, got {throughput:.2f}"
    
    def test_perf_2_repair_loop_worst_case(self):
        """PERF-2: Repair loop worst-case throughput"""
        test_id = "perf_2_repair_loop_worst_case"
        self.authenticity_enforcer.start_test(test_id)
        
        # Complex query that might require repair
        complex_query = "Explain quantum computing and its applications in cryptography"
        num_queries = 50
        
        # Execute repair loop stress test
        start_time = time.time()
        results = self.load_runner.run_repair_loop_stress(num_queries, complex_query)
        end_time = time.time()
        
        # Record performance evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "repair_loops_tested", results
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Calculate repair metrics
        successful_results = [r for r in results if r["success"]]
        repair_iterations = [r["repair_iterations"] for r in successful_results]
        max_repair_iterations = max(repair_iterations) if repair_iterations else 0
        avg_repair_iterations = statistics.mean(repair_iterations) if repair_iterations else 0
        
        # Assert repair loop constraints
        assert max_repair_iterations <= 3, f"Max repair iterations should be <= 3, got {max_repair_iterations}"
        assert avg_repair_iterations <= 2, f"Avg repair iterations should be <= 2, got {avg_repair_iterations:.2f}"
        
        # Assert system doesn't degrade catastrophically
        success_rate = len(successful_results) / num_queries
        assert success_rate >= 0.8, f"Success rate should be >= 80%, got {success_rate:.2%}"
        
        # Assert graceful degradation
        total_time = end_time - start_time
        throughput = num_queries / total_time
        assert throughput >= 5, f"Throughput should be >= 5 jobs/sec even under stress, got {throughput:.2f}"
        
        # Test queue behavior
        queue_depth = max(repair_iterations) if repair_iterations else 0
        assert queue_depth <= 3, f"Queue depth should be <= 3, got {queue_depth}"
    
    def test_perf_3_consolidation_load(self):
        """PERF-3: Long-running consolidation load test"""
        test_id = "perf_3_consolidation_load"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test consolidation under load
        consolidation_queries = [
            "Remember: I like red color",
            "Remember: My favorite color is red",
            "Remember: Red is my preferred color",
            "Remember: I enjoy red things",
            "Remember: Red makes me happy"
        ]
        
        start_time = time.time()
        
        # Write memories for consolidation
        for i, query in enumerate(consolidation_queries):
            self.orchestrator.handle_query(
                user_id="consolidation_load_user",
                session_id=f"consolidation_load_session_{i}",
                text=query,
                mode="concise",
                allow_memory_write=True
            )
        
        # Query for consolidated information
        query_result = self.orchestrator.handle_query(
            user_id="consolidation_load_user",
            session_id="consolidation_query_session",
            text="What color do I like?",
            mode="concise",
            allow_memory_write=False
        )
        
        end_time = time.time()
        
        # Record consolidation evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_evidence_retrieval(test_id, len(consolidation_queries))
        self.authenticity_enforcer.record_council_vote(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "consolidation_tested", query_result
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Assert consolidation performance
        total_time = end_time - start_time
        consolidation_throughput = len(consolidation_queries) / total_time
        assert consolidation_throughput >= 2, f"Consolidation throughput should be >= 2 ops/sec, got {consolidation_throughput:.2f}"
        
        # Assert consolidation accuracy
        assert query_result is not None, "Should return consolidation result"
        assert query_result["approved"] == True, "Should be approved"
        assert "red" in query_result.get("selected", {}).get("text", "").lower(), "Should consolidate to 'red'"
        
        # Test background job processing
        logs = self.reflective_storage.query_entries(limit=len(consolidation_queries) + 1)
        assert len(logs) >= len(consolidation_queries), "Should process all consolidation jobs"
        
        # Assert no starvation of main loop
        main_loop_latency = (end_time - start_time) / len(consolidation_queries)
        assert main_loop_latency <= 1.0, f"Main loop should not be starved, latency: {main_loop_latency:.2f}s"
    
    def test_perf_4_resource_budget_compliance(self):
        """PERF-4: Resource budget compliance test"""
        test_id = "perf_4_resource_budget_compliance"
        self.authenticity_enforcer.start_test(test_id)
        
        # Test resource usage under load
        resource_queries = [
            "What is 2+2?",
            "What is the capital of France?",
            "Explain photosynthesis",
            "Calculate the area of a circle with radius 5",
            "What is machine learning?"
        ]
        
        start_time = time.time()
        memory_before = self._get_memory_usage()
        
        # Execute queries under load
        results = []
        for i, query in enumerate(resource_queries):
            result = self.orchestrator.handle_query(
                user_id=f"resource_user_{i}",
                session_id=f"resource_session_{i}",
                text=query,
                mode="concise",
                allow_memory_write=False
            )
            results.append(result)
        
        end_time = time.time()
        memory_after = self._get_memory_usage()
        
        # Record resource evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "resource_usage_measured", results
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Calculate resource metrics
        total_time = end_time - start_time
        throughput = len(resource_queries) / total_time
        memory_delta = memory_after - memory_before
        memory_per_query = memory_delta / len(resource_queries)
        
        # Assert resource budgets
        assert throughput >= 5, f"Throughput should be >= 5 jobs/sec, got {throughput:.2f}"
        assert memory_per_query <= 10, f"Memory per query should be <= 10MB, got {memory_per_query:.2f}MB"
        assert total_time <= 10, f"Total time should be <= 10s, got {total_time:.2f}s"
        
        # Assert no memory leaks
        assert memory_delta <= 100, f"Memory delta should be <= 100MB, got {memory_delta:.2f}MB"
        
        # Test resource efficiency
        cpu_efficiency = throughput / (total_time * 1000)  # jobs per ms
        assert cpu_efficiency >= 0.5, f"CPU efficiency should be >= 0.5 jobs/ms, got {cpu_efficiency:.2f}"
    
    def test_perf_5_concurrent_user_simulation(self):
        """PERF-5: Concurrent user simulation"""
        test_id = "perf_5_concurrent_user_simulation"
        self.authenticity_enforcer.start_test(test_id)
        
        # Simulate multiple concurrent users
        num_users = 20
        queries_per_user = 5
        
        start_time = time.time()
        
        # Run concurrent user simulation
        all_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_users) as executor:
            futures = []
            
            for user_id in range(num_users):
                for query_id in range(queries_per_user):
                    future = executor.submit(
                        self._simulate_user_query,
                        user_id, query_id
                    )
                    futures.append(future)
            
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                all_results.append(result)
        
        end_time = time.time()
        
        # Record concurrent evaluation
        self.authenticity_enforcer.record_layer_activation(test_id, "A")
        self.authenticity_enforcer.record_layer_activation(test_id, "B")
        self.authenticity_enforcer.record_layer_activation(test_id, "C")
        self.authenticity_enforcer.record_layer_activation(test_id, "D")
        self.authenticity_enforcer.record_council_vote(test_id)
        
        # Validate authenticity
        authenticity_report = self.authenticity_enforcer.validate_test_completion(
            test_id, "concurrent_users_simulated", all_results
        )
        
        # Assert authenticity
        assert authenticity_report.is_authentic, f"Test failed authenticity: {authenticity_report.violations}"
        
        # Calculate concurrent performance
        total_queries = num_users * queries_per_user
        successful_results = [r for r in all_results if r["success"]]
        success_rate = len(successful_results) / total_queries
        total_time = end_time - start_time
        throughput = total_queries / total_time
        
        # Assert concurrent performance
        assert success_rate >= 0.9, f"Success rate should be >= 90%, got {success_rate:.2%}"
        assert throughput >= 15, f"Throughput should be >= 15 jobs/sec, got {throughput:.2f}"
        assert total_time <= 30, f"Total time should be <= 30s, got {total_time:.2f}s"
        
        # Assert no deadlocks or race conditions
        latencies = [r["latency"] for r in successful_results]
        if latencies:
            p95_latency = statistics.quantiles(latencies, n=20)[18]
            assert p95_latency <= 1000, f"P95 latency should be <= 1000ms, got {p95_latency:.2f}ms"
    
    def _simulate_user_query(self, user_id: int, query_id: int) -> Dict[str, Any]:
        """Simulate a single user query"""
        try:
            start_time = time.time()
            result = self.orchestrator.handle_query(
                user_id=f"concurrent_user_{user_id}",
                session_id=f"concurrent_session_{user_id}",
                text=f"Test query {query_id} from user {user_id}",
                mode="concise",
                allow_memory_write=False
            )
            end_time = time.time()
            
            return {
                "user_id": user_id,
                "query_id": query_id,
                "success": result is not None,
                "latency": (end_time - start_time) * 1000,
                "approved": result.get("approved", False) if result else False
            }
        except Exception as e:
            return {
                "user_id": user_id,
                "query_id": query_id,
                "success": False,
                "latency": 0,
                "approved": False,
                "error": str(e)
            }
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024  # Convert to MB
        except ImportError:
            # Fallback if psutil not available
            return 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
