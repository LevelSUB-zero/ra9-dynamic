"""
Comprehensive test runner for Part D Council system
"""

import pytest
import sys
import os
import time
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

def run_part_d_tests():
    """Run all Part D tests with comprehensive reporting"""
    
    print("=" * 80)
    print("PART D - COUNCIL + REFLECTIVE/TRUST ENGINE TEST SUITE")
    print("=" * 80)
    
    # Test categories
    test_categories = [
        {
            "name": "Unit Tests",
            "path": "tests/part_d/test_evidence.py",
            "description": "Evidence verification, claim extraction, alignment, agents, aggregator"
        },
        {
            "name": "Integration Tests", 
            "path": "tests/part_d/test_integration.py",
            "description": "End-to-end workflow, component integration"
        },
        {
            "name": "Adversarial Tests",
            "path": "tests/part_d/test_adversarial.py", 
            "description": "Security, robustness, attack resistance"
        }
    ]
    
    total_tests = 0
    total_passed = 0
    total_failed = 0
    results = {}
    
    for category in test_categories:
        print(f"\n{'=' * 60}")
        print(f"RUNNING {category['name'].upper()}")
        print(f"{'=' * 60}")
        print(f"Description: {category['description']}")
        print(f"Path: {category['path']}")
        
        if not os.path.exists(category['path']):
            print(f"❌ Test file not found: {category['path']}")
            continue
        
        # Run tests for this category
        start_time = time.time()
        
        try:
            # Run pytest for this specific test file
            result = pytest.main([
                category['path'],
                '-v',
                '--tb=short',
                '--disable-warnings',
                '--no-header',
                '--no-summary'
            ])
            
            end_time = time.time()
            duration = end_time - start_time
            
            # Parse results (simplified)
            if result == 0:
                status = "✅ PASSED"
                passed = 1
                failed = 0
            else:
                status = "❌ FAILED"
                passed = 0
                failed = 1
            
            print(f"\n{status} - Duration: {duration:.2f}s")
            
            results[category['name']] = {
                'status': status,
                'duration': duration,
                'passed': passed,
                'failed': failed
            }
            
            total_tests += 1
            total_passed += passed
            total_failed += failed
            
        except Exception as e:
            print(f"❌ ERROR running tests: {e}")
            results[category['name']] = {
                'status': '❌ ERROR',
                'duration': 0,
                'passed': 0,
                'failed': 1
            }
            total_tests += 1
            total_failed += 1
    
    # Print summary
    print(f"\n{'=' * 80}")
    print("TEST SUMMARY")
    print(f"{'=' * 80}")
    
    for category_name, result in results.items():
        print(f"{category_name:20} | {result['status']:15} | {result['duration']:6.2f}s")
    
    print(f"{'=' * 80}")
    print(f"TOTAL: {total_tests} test categories")
    print(f"PASSED: {total_passed}")
    print(f"FAILED: {total_failed}")
    
    if total_failed == 0:
        print(f"\n🎉 ALL TESTS PASSED! Part D is ready for production.")
    else:
        print(f"\n⚠️  {total_failed} test categories failed. Review and fix issues.")
    
    return total_failed == 0


def run_specific_test_category(category_name):
    """Run a specific test category"""
    
    test_files = {
        "evidence": "tests/part_d/test_evidence.py",
        "claims": "tests/part_d/test_claims.py", 
        "alignment": "tests/part_d/test_alignment.py",
        "agents": "tests/part_d/test_council_agents.py",
        "aggregator": "tests/part_d/test_aggregator.py",
        "integration": "tests/part_d/test_integration.py",
        "adversarial": "tests/part_d/test_adversarial.py"
    }
    
    if category_name not in test_files:
        print(f"Unknown test category: {category_name}")
        print(f"Available categories: {', '.join(test_files.keys())}")
        return False
    
    test_file = test_files[category_name]
    
    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        return False
    
    print(f"Running {category_name} tests...")
    print(f"File: {test_file}")
    
    result = pytest.main([
        test_file,
        '-v',
        '--tb=short',
        '--disable-warnings'
    ])
    
    return result == 0


def run_performance_tests():
    """Run performance tests"""
    
    print("=" * 60)
    print("PERFORMANCE TESTS")
    print("=" * 60)
    
    # Import test modules
    try:
        from tests.part_d.test_integration import TestCouncilIntegration
        
        # Create test instance
        test_instance = TestCouncilIntegration()
        test_instance.setup_method()
        
        # Run performance test
        print("Running performance test...")
        test_instance.test_performance_metrics()
        
        print("✅ Performance tests passed")
        return True
        
    except Exception as e:
        print(f"❌ Performance tests failed: {e}")
        return False


def main():
    """Main test runner entry point"""
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "all":
            success = run_part_d_tests()
        elif command == "performance":
            success = run_performance_tests()
        elif command in ["evidence", "claims", "alignment", "agents", "aggregator", "integration", "adversarial"]:
            success = run_specific_test_category(command)
        else:
            print(f"Unknown command: {command}")
            print("Available commands: all, performance, evidence, claims, alignment, agents, aggregator, integration, adversarial")
            success = False
        
        sys.exit(0 if success else 1)
    
    else:
        # Default: run all tests
        success = run_part_d_tests()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
