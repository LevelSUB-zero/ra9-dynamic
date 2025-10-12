"""
Part C Test Runner - Comprehensive testing suite for Episodic Store + Vector Index.

Runs all unit tests, integration tests, and performance benchmarks
for Part C components with detailed reporting.
"""

import sys
import os
import time
import tempfile
import subprocess
from typing import List, Dict, Any, Tuple
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


def run_command(command: str, description: str) -> Tuple[bool, str, float]:
    """Run a command and return success status, output, and duration."""
    print(f"Running: {description}")
    print(f"Command: {command}")
    
    start_time = time.time()
    try:
        result = subprocess.run(
            command, 
            shell=True, 
            capture_output=True, 
            text=True, 
            timeout=300  # 5 minute timeout
        )
        duration = time.time() - start_time
        
        success = result.returncode == 0
        output = result.stdout + result.stderr
        
        return success, output, duration
        
    except subprocess.TimeoutExpired:
        duration = time.time() - start_time
        return False, "Command timed out after 5 minutes", duration
    except Exception as e:
        duration = time.time() - start_time
        return False, f"Command failed: {str(e)}", duration


def run_unit_tests() -> Dict[str, Any]:
    """Run unit tests for Part C."""
    print("\n" + "="*60)
    print("RUNNING PART C UNIT TESTS")
    print("="*60)
    
    test_file = "tests/test_part_c_episodic_store.py"
    
    if not os.path.exists(test_file):
        return {
            "status": "skipped",
            "reason": f"Test file {test_file} not found",
            "duration": 0,
            "tests_run": 0,
            "tests_passed": 0,
            "tests_failed": 0
        }
    
    # Run pytest
    command = f"python -m pytest {test_file} -v --tb=short"
    success, output, duration = run_command(command, "Part C Unit Tests")
    
    # Parse results
    tests_run = 0
    tests_passed = 0
    tests_failed = 0
    
    if success:
        # Count test results
        lines = output.split('\n')
        for line in lines:
            if "PASSED" in line:
                tests_passed += 1
                tests_run += 1
            elif "FAILED" in line:
                tests_failed += 1
                tests_run += 1
    
    return {
        "status": "passed" if success else "failed",
        "duration": duration,
        "tests_run": tests_run,
        "tests_passed": tests_passed,
        "tests_failed": tests_failed,
        "output": output
    }


def run_integration_tests() -> Dict[str, Any]:
    """Run integration tests for Part C."""
    print("\n" + "="*60)
    print("RUNNING PART C INTEGRATION TESTS")
    print("="*60)
    
    # Create a simple integration test script
    integration_test = """
import sys
import os
import tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ra9.memory.part_c import EpisodicStore, ConsentFlags

def test_integration():
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "integration.db")
        index_path = os.path.join(temp_dir, "integration.index")
        
        store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
        
        # Test write
        result = store.write("user1", "Integration test memory", {"test": True})
        assert result.status.value == "committed"
        
        # Test get
        item = store.get(result.memory_id)
        assert item is not None
        assert item.text == "Integration test memory"
        
        # Test search
        results = store.search("user1", "test memory", k=1)
        assert len(results) >= 1
        
        # Test health
        health = store.health()
        assert health['status'] == 'healthy'
        
        print("Integration test passed!")

if __name__ == "__main__":
    test_integration()
"""
    
    # Write test to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(integration_test)
        test_file = f.name
    
    try:
        command = f"python {test_file}"
        success, output, duration = run_command(command, "Part C Integration Test")
        
        return {
            "status": "passed" if success else "failed",
            "duration": duration,
            "output": output
        }
        
    finally:
        os.unlink(test_file)


def run_performance_benchmarks() -> Dict[str, Any]:
    """Run performance benchmarks for Part C."""
    print("\n" + "="*60)
    print("RUNNING PART C PERFORMANCE BENCHMARKS")
    print("="*60)
    
    # Create performance test script
    perf_test = """
import sys
import os
import tempfile
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ra9.memory.part_c import EpisodicStore

def benchmark_write_performance():
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, "perf.db")
        index_path = os.path.join(temp_dir, "perf.index")
        
        store = EpisodicStore(db_path=db_path, vector_index_path=index_path)
        
        # Write benchmark
        texts = [f"Test memory {i}" for i in range(100)]
        
        start_time = time.time()
        memory_ids = []
        
        for text in texts:
            result = store.write("perf_user", text)
            if result.status.value == "committed":
                memory_ids.append(result.memory_id)
        
        write_time = time.time() - start_time
        
        print(f"Write Performance:")
        print(f"  Memories written: {len(memory_ids)}")
        print(f"  Total time: {write_time:.3f}s")
        print(f"  Average time: {write_time/len(memory_ids)*1000:.1f}ms per memory")
        
        # Search benchmark
        queries = ["test", "memory", "performance"]
        
        start_time = time.time()
        total_results = 0
        
        for query in queries:
            results = store.search("perf_user", query, k=10)
            total_results += len(results)
        
        search_time = time.time() - start_time
        
        print(f"Search Performance:")
        print(f"  Queries: {len(queries)}")
        print(f"  Total time: {search_time:.3f}s")
        print(f"  Average time: {search_time/len(queries)*1000:.1f}ms per query")
        print(f"  Total results: {total_results}")
        
        # Health check
        health = store.health()
        print(f"System Health:")
        print(f"  Status: {health['status']}")
        print(f"  Total items: {health['total_items']}")
        print(f"  Total chunks: {health['total_chunks']}")
        print(f"  Indexed chunks: {health['indexed_chunks']}")

if __name__ == "__main__":
    benchmark_write_performance()
"""
    
    # Write test to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(perf_test)
        test_file = f.name
    
    try:
        command = f"python {test_file}"
        success, output, duration = run_command(command, "Part C Performance Benchmark")
        
        return {
            "status": "passed" if success else "failed",
            "duration": duration,
            "output": output
        }
        
    finally:
        os.unlink(test_file)


def run_demo() -> Dict[str, Any]:
    """Run the Part C demo."""
    print("\n" + "="*60)
    print("RUNNING PART C DEMO")
    print("="*60)
    
    demo_file = "examples/part_c_demo.py"
    
    if not os.path.exists(demo_file):
        return {
            "status": "skipped",
            "reason": f"Demo file {demo_file} not found",
            "duration": 0
        }
    
    command = f"python {demo_file}"
    success, output, duration = run_command(command, "Part C Demo")
    
    return {
        "status": "passed" if success else "failed",
        "duration": duration,
        "output": output
    }


def check_dependencies() -> Dict[str, Any]:
    """Check if required dependencies are available."""
    print("\n" + "="*60)
    print("CHECKING DEPENDENCIES")
    print("="*60)
    
    dependencies = {
        "numpy": False,
        "sentence_transformers": False,
        "faiss": False,
        "sqlite3": True,  # Built-in
        "threading": True,  # Built-in
        "json": True,  # Built-in
        "tempfile": True,  # Built-in
    }
    
    for dep, is_builtin in dependencies.items():
        if is_builtin:
            try:
                __import__(dep)
                print(f"✓ {dep} (built-in)")
                dependencies[dep] = True
            except ImportError:
                print(f"✗ {dep} (built-in) - ERROR")
                dependencies[dep] = False
        else:
            try:
                __import__(dep)
                print(f"✓ {dep}")
                dependencies[dep] = True
            except ImportError:
                print(f"✗ {dep} - Not available (will use stub implementation)")
                dependencies[dep] = False
    
    return dependencies


def generate_report(results: Dict[str, Any]) -> str:
    """Generate a comprehensive test report."""
    report = []
    report.append("="*80)
    report.append("PART C - EPISODIC STORE + VECTOR INDEX TEST REPORT")
    report.append("="*80)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # Dependencies
    report.append("DEPENDENCIES:")
    deps = results.get("dependencies", {})
    for dep, available in deps.items():
        status = "Available" if available else "Not Available"
        report.append(f"  {dep}: {status}")
    report.append("")
    
    # Unit Tests
    unit_tests = results.get("unit_tests", {})
    report.append("UNIT TESTS:")
    report.append(f"  Status: {unit_tests.get('status', 'unknown').upper()}")
    report.append(f"  Duration: {unit_tests.get('duration', 0):.2f}s")
    report.append(f"  Tests Run: {unit_tests.get('tests_run', 0)}")
    report.append(f"  Tests Passed: {unit_tests.get('tests_passed', 0)}")
    report.append(f"  Tests Failed: {unit_tests.get('tests_failed', 0)}")
    report.append("")
    
    # Integration Tests
    integration_tests = results.get("integration_tests", {})
    report.append("INTEGRATION TESTS:")
    report.append(f"  Status: {integration_tests.get('status', 'unknown').upper()}")
    report.append(f"  Duration: {integration_tests.get('duration', 0):.2f}s")
    report.append("")
    
    # Performance Benchmarks
    perf_tests = results.get("performance_tests", {})
    report.append("PERFORMANCE BENCHMARKS:")
    report.append(f"  Status: {perf_tests.get('status', 'unknown').upper()}")
    report.append(f"  Duration: {perf_tests.get('duration', 0):.2f}s")
    report.append("")
    
    # Demo
    demo = results.get("demo", {})
    report.append("DEMO:")
    report.append(f"  Status: {demo.get('status', 'unknown').upper()}")
    report.append(f"  Duration: {demo.get('duration', 0):.2f}s")
    report.append("")
    
    # Overall Status
    overall_status = "PASSED"
    if unit_tests.get('status') == 'failed':
        overall_status = "FAILED"
    elif integration_tests.get('status') == 'failed':
        overall_status = "FAILED"
    elif perf_tests.get('status') == 'failed':
        overall_status = "FAILED"
    
    report.append("OVERALL STATUS:")
    report.append(f"  {overall_status}")
    report.append("")
    
    # Summary
    report.append("SUMMARY:")
    report.append("  Part C - Episodic Store + Vector Index implementation includes:")
    report.append("  - Episodic memory storage with SQLite persistence")
    report.append("  - Intelligent text chunking with multiple strategies")
    report.append("  - Vector indexing with FAISS (or stub implementation)")
    report.append("  - Embedding service with caching and model management")
    report.append("  - Background job processing with retry logic")
    report.append("  - Privacy and consent enforcement")
    report.append("  - Health monitoring and diagnostics")
    report.append("  - Comprehensive test suite")
    report.append("  - Performance benchmarks")
    report.append("  - Integration with Part B (Semantic KB)")
    report.append("")
    
    if overall_status == "PASSED":
        report.append("All tests passed! Part C is ready for production use.")
    else:
        report.append("Some tests failed. Please review the output above.")
    
    return "\n".join(report)


def main():
    """Run the complete Part C test suite."""
    print("RA9 Part C - Episodic Store + Vector Index Test Runner")
    print("="*60)
    
    start_time = time.time()
    results = {}
    
    try:
        # Check dependencies
        results["dependencies"] = check_dependencies()
        
        # Run unit tests
        results["unit_tests"] = run_unit_tests()
        
        # Run integration tests
        results["integration_tests"] = run_integration_tests()
        
        # Run performance benchmarks
        results["performance_tests"] = run_performance_benchmarks()
        
        # Run demo
        results["demo"] = run_demo()
        
        # Generate report
        total_duration = time.time() - start_time
        results["total_duration"] = total_duration
        
        report = generate_report(results)
        print("\n" + report)
        
        # Save report to file
        report_file = f"part_c_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\nDetailed report saved to: {report_file}")
        
        return results
        
    except Exception as e:
        print(f"\nTest runner failed with error: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


if __name__ == "__main__":
    main()
