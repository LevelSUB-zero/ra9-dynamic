"""
Test Runner for Part D - Council + Reflective/Trust Engine

Comprehensive test suite runner that executes all Part D tests,
benchmarks, and demos with detailed reporting.
"""

import os
import sys
import time
import subprocess
import tempfile
from datetime import datetime
from typing import Dict, List, Any


def run_command(command: str, description: str) -> Dict[str, Any]:
    """Run a command and return results."""
    print(f"Running: {description}")
    print(f"Command: {command}")
    print("-" * 50)
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        end_time = time.time()
        duration = end_time - start_time
        
        return {
            "success": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "duration": duration,
            "description": description
        }
        
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "returncode": -1,
            "stdout": "",
            "stderr": "Command timed out after 5 minutes",
            "duration": 300,
            "description": description
        }
    except Exception as e:
        return {
            "success": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(e),
            "duration": 0,
            "description": description
        }


def run_tests() -> List[Dict[str, Any]]:
    """Run all Part D tests."""
    print("=" * 60)
    print("PART D TEST SUITE RUNNER")
    print("=" * 60)
    
    results = []
    
    # Test 1: Unit tests
    print("\n1. Running Unit Tests...")
    result = run_command(
        "python -m pytest tests/test_part_d_council_trust.py -v --tb=short",
        "Part D Unit Tests"
    )
    results.append(result)
    
    # Test 2: Integration tests
    print("\n2. Running Integration Tests...")
    result = run_command(
        "python -m pytest tests/test_part_d_council_trust.py::TestIntegration -v --tb=short",
        "Part D Integration Tests"
    )
    results.append(result)
    
    # Test 3: Council evaluation tests
    print("\n3. Running Council Evaluation Tests...")
    result = run_command(
        "python -m pytest tests/test_part_d_council_trust.py::TestCouncil -v --tb=short",
        "Council Evaluation Tests"
    )
    results.append(result)
    
    # Test 4: Reflective logging tests
    print("\n4. Running Reflective Logging Tests...")
    result = run_command(
        "python -m pytest tests/test_part_d_council_trust.py::TestReflective -v --tb=short",
        "Reflective Logging Tests"
    )
    results.append(result)
    
    # Test 5: Trust engine tests
    print("\n5. Running Trust Engine Tests...")
    result = run_command(
        "python -m pytest tests/test_part_d_council_trust.py::TestTrustEngine -v --tb=short",
        "Trust Engine Tests"
    )
    results.append(result)
    
    # Test 6: Evidence manager tests
    print("\n6. Running Evidence Manager Tests...")
    result = run_command(
        "python -m pytest tests/test_part_d_council_trust.py::TestEvidenceManager -v --tb=short",
        "Evidence Manager Tests"
    )
    results.append(result)
    
    return results


def run_demos() -> List[Dict[str, Any]]:
    """Run Part D demos."""
    print("\n" + "=" * 60)
    print("PART D DEMO RUNNER")
    print("=" * 60)
    
    results = []
    
    # Demo 1: Complete Part D demo
    print("\n1. Running Complete Part D Demo...")
    result = run_command(
        "python examples/part_d_demo.py",
        "Complete Part D Demo"
    )
    results.append(result)
    
    return results


def run_benchmarks() -> List[Dict[str, Any]]:
    """Run performance benchmarks."""
    print("\n" + "=" * 60)
    print("PART D BENCHMARK RUNNER")
    print("=" * 60)
    
    results = []
    
    # Benchmark 1: Council evaluation performance
    print("\n1. Running Council Evaluation Benchmark...")
    benchmark_script = """
import time
from ra9.memory.part_d import Council, AgentOutput, EvidenceObject, EvidenceType
from datetime import datetime

council = Council()

# Create test data
candidates = [
    AgentOutput(
        candidate_id=f"cand_{i}",
        agent_id=f"agent_{i}",
        text=f"Test response {i}",
        agent_confidence=0.8,
        reasoning_trace=[],
        provenance={},
        resource_cost={}
    ) for i in range(10)
]

evidence = [
    EvidenceObject(
        evidence_id=f"ev_{i}",
        type=EvidenceType.SEMANTIC,
        source=f"kb:test_{i}",
        content_snippet=f"test_data_{i}",
        confidence=0.9,
        signed_by="MemoryManager:v1",
        signature="test_signature",
        timestamp=datetime.now()
    ) for i in range(5)
]

# Benchmark
start_time = time.time()
for i in range(100):
    result = council.evaluate(f"job_{i}", candidates, evidence, {})
end_time = time.time()

print(f"Evaluated 100 jobs with 10 candidates each in {end_time - start_time:.3f}s")
print(f"Average time per evaluation: {(end_time - start_time) / 100 * 1000:.1f}ms")
"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(benchmark_script)
        f.flush()
        
        result = run_command(
            f"python {f.name}",
            "Council Evaluation Benchmark"
        )
        results.append(result)
        
        os.unlink(f.name)
    
    return results


def generate_report(results: List[Dict[str, Any]], report_file: str):
    """Generate comprehensive test report."""
    print(f"\nGenerating report: {report_file}")
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# Part D Test Report\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        
        # Summary
        total_tests = len(results)
        passed_tests = sum(1 for r in results if r['success'])
        failed_tests = total_tests - passed_tests
        
        f.write("## Summary\n\n")
        f.write(f"- Total Tests: {total_tests}\n")
        f.write(f"- Passed: {passed_tests}\n")
        f.write(f"- Failed: {failed_tests}\n")
        f.write(f"- Success Rate: {passed_tests/total_tests*100:.1f}%\n\n")
        
        # Detailed results
        f.write("## Detailed Results\n\n")
        
        for i, result in enumerate(results, 1):
            f.write(f"### Test {i}: {result['description']}\n\n")
            f.write(f"- **Status**: {'PASSED' if result['success'] else 'FAILED'}\n")
            f.write(f"- **Duration**: {result['duration']:.3f}s\n")
            f.write(f"- **Return Code**: {result['returncode']}\n\n")
            
            if result['stdout']:
                f.write("**Output:**\n```\n")
                f.write(result['stdout'])
                f.write("\n```\n\n")
            
            if result['stderr']:
                f.write("**Errors:**\n```\n")
                f.write(result['stderr'])
                f.write("\n```\n\n")
            
            f.write("---\n\n")
        
        # Recommendations
        f.write("## Recommendations\n\n")
        
        if failed_tests == 0:
            f.write("All tests passed! Part D is ready for production.\n")
        else:
            f.write("Some tests failed. Please review the errors above and fix them before deployment.\n")
        
        f.write("\n## Next Steps\n\n")
        f.write("1. Review any failed tests\n")
        f.write("2. Fix identified issues\n")
        f.write("3. Re-run tests to verify fixes\n")
        f.write("4. Deploy to staging environment\n")
        f.write("5. Run integration tests with other parts\n")


def main():
    """Main test runner function."""
    print("RA9 Part D - Council + Reflective/Trust Engine Test Runner")
    print("=" * 60)
    
    # Change to project root
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    
    all_results = []
    
    try:
        # Run tests
        test_results = run_tests()
        all_results.extend(test_results)
        
        # Run demos
        demo_results = run_demos()
        all_results.extend(demo_results)
        
        # Run benchmarks
        benchmark_results = run_benchmarks()
        all_results.extend(benchmark_results)
        
        # Generate report
        report_file = "part_d_test_report.md"
        generate_report(all_results, report_file)
        
        # Print summary
        print("\n" + "=" * 60)
        print("TEST RUNNER SUMMARY")
        print("=" * 60)
        
        total_tests = len(all_results)
        passed_tests = sum(1 for r in all_results if r['success'])
        failed_tests = total_tests - passed_tests
        
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests}")
        print(f"Failed: {failed_tests}")
        print(f"Success Rate: {passed_tests/total_tests*100:.1f}%")
        print(f"Report: {report_file}")
        
        if failed_tests == 0:
            print("\nAll tests passed! Part D is working correctly.")
            return 0
        else:
            print(f"\n{failed_tests} tests failed. Please review the report for details.")
            return 1
            
    except Exception as e:
        print(f"\nTest runner failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
