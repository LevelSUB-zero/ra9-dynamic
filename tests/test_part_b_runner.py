"""
Part B Test Runner - Comprehensive testing for Semantic Knowledge Base components.

Runs all unit tests, integration tests, and performance benchmarks for Part B.
"""

import pytest
import tempfile
import os
import time
import json
from typing import Dict, Any

from ra9.memory.part_b import (
    SemanticKB, SemanticEntry, SemanticCandidate,
    Consolidator, ConsolidationResult, EpisodicCluster,
    SemanticIndex, PartBHealthMonitor, ComponentHealth
)


def run_part_b_tests():
    """Run all Part B tests."""
    print("🧠 Running Part B - Semantic Knowledge Base Tests")
    print("=" * 60)
    
    # Run pytest tests
    test_args = [
        "tests/test_part_b_semantic_kb.py",
        "-v",
        "--tb=short",
        "--color=yes"
    ]
    
    exit_code = pytest.main(test_args)
    
    if exit_code == 0:
        print("\n✅ All Part B tests passed!")
    else:
        print("\n❌ Some Part B tests failed!")
    
    return exit_code == 0


def run_integration_demo():
    """Run integration demo showing Part B functionality."""
    print("\n🔬 Part B Integration Demo")
    print("=" * 40)
    
    # Create temporary databases
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as kb_file:
        kb_path = kb_file.name
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as index_file:
        index_path = index_file.name
    
    try:
        # Initialize components
        semantic_kb = SemanticKB(db_path=kb_path)
        consolidator = Consolidator(min_cluster_size=2, confidence_threshold=0.7)
        semantic_index = SemanticIndex(db_path=index_path)
        health_monitor = PartBHealthMonitor(semantic_kb, consolidator, semantic_index)
        
        print("✅ Components initialized")
        
        # Demo 1: Basic semantic fact storage
        print("\n📝 Demo 1: Basic Semantic Fact Storage")
        user_id = "demo_user"
        
        fact_id = semantic_kb.put(user_id, "favorite_color", "blue", 0.9, ["mem_1", "mem_2"])
        print(f"   Stored fact: favorite_color = blue (ID: {fact_id})")
        
        entry = semantic_kb.get(user_id, "favorite_color")
        print(f"   Retrieved: {entry.canonical_key} = {entry.value} (confidence: {entry.confidence})")
        
        # Demo 2: Versioning
        print("\n🔄 Demo 2: Versioning")
        semantic_kb.put(user_id, "favorite_color", "red", 0.8, ["mem_3"])
        entry = semantic_kb.get(user_id, "favorite_color")
        print(f"   Updated: {entry.canonical_key} = {entry.value} (version: {entry.version})")
        
        # Demo 3: Consolidation
        print("\n🧩 Demo 3: Memory Consolidation")
        memories = [
            {
                "id": "mem_1",
                "text": "My favorite food is pizza",
                "event_type": "preference",
                "timestamp": int(time.time()) - 3600
            },
            {
                "id": "mem_2",
                "text": "I love pizza",
                "event_type": "preference", 
                "timestamp": int(time.time()) - 1800
            },
            {
                "id": "mem_3",
                "text": "Pizza is my favorite",
                "event_type": "preference",
                "timestamp": int(time.time()) - 900
            }
        ]
        
        result = consolidator.consolidate(user_id, memories, auto_commit_threshold=0.8)
        print(f"   Consolidated {result.stats['total_memories']} memories into {result.stats['candidates_generated']} candidates")
        
        for candidate in result.candidates:
            print(f"   Candidate: {candidate.canonical_key} = {candidate.value} (confidence: {candidate.confidence:.2f})")
        
        # Demo 4: Semantic Search
        print("\n🔍 Demo 4: Semantic Search")
        semantic_index.index_fact(fact_id, "favorite_color", "red", user_id)
        
        # Add more facts for search
        food_fact_id = semantic_kb.put(user_id, "favorite_food", "pizza", 0.8, ["mem_1", "mem_2"])
        semantic_index.index_fact(food_fact_id, "favorite_food", "pizza", user_id)
        
        search_results = semantic_index.search(user_id, "color", k=5)
        print(f"   Search 'color': {len(search_results)} results")
        for fact_id, score in search_results:
            entry = semantic_kb.get(user_id, "favorite_color")
            print(f"   Found: {entry.canonical_key} = {entry.value} (score: {score:.3f})")
        
        # Demo 5: Health Monitoring
        print("\n💊 Demo 5: Health Monitoring")
        health = health_monitor.health()
        print(f"   Overall status: {health['status']}")
        print(f"   Components: {list(health['components'].keys())}")
        
        for comp_name, comp_health in health['components'].items():
            print(f"   {comp_name}: {comp_health['status']}")
        
        print("\n✅ Integration demo completed successfully!")
        
    finally:
        # Cleanup
        os.unlink(kb_path)
        os.unlink(index_path)


def run_performance_benchmark():
    """Run performance benchmarks for Part B components."""
    print("\n⚡ Part B Performance Benchmark")
    print("=" * 40)
    
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as kb_file:
        kb_path = kb_file.name
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as index_file:
        index_path = index_file.name
    
    try:
        semantic_kb = SemanticKB(db_path=kb_path)
        semantic_index = SemanticIndex(db_path=index_path)
        
        user_id = "benchmark_user"
        num_facts = 1000
        
        # Benchmark 1: Write performance
        print(f"\n📊 Benchmark 1: Writing {num_facts} facts")
        start_time = time.time()
        
        for i in range(num_facts):
            semantic_kb.put(user_id, f"fact_{i}", f"value_{i}", 0.8, [f"mem_{i}"])
        
        write_time = time.time() - start_time
        print(f"   Write time: {write_time:.3f}s ({num_facts/write_time:.0f} facts/sec)")
        
        # Benchmark 2: Read performance
        print(f"\n📊 Benchmark 2: Reading {num_facts} facts")
        start_time = time.time()
        
        for i in range(num_facts):
            semantic_kb.get(user_id, f"fact_{i}")
        
        read_time = time.time() - start_time
        print(f"   Read time: {read_time:.3f}s ({num_facts/read_time:.0f} facts/sec)")
        
        # Benchmark 3: Search performance
        print(f"\n📊 Benchmark 3: Search performance")
        start_time = time.time()
        
        for i in range(100):
            semantic_index.search(user_id, f"value_{i}", k=10)
        
        search_time = time.time() - start_time
        print(f"   Search time: {search_time:.3f}s ({100/search_time:.0f} searches/sec)")
        
        print("\n✅ Performance benchmark completed!")
        
    finally:
        os.unlink(kb_path)
        os.unlink(index_path)


def main():
    """Main test runner."""
    print("🧠 RA9 Part B - Semantic Knowledge Base Test Suite")
    print("=" * 60)
    
    # Run tests
    tests_passed = run_part_b_tests()
    
    if tests_passed:
        # Run integration demo
        run_integration_demo()
        
        # Run performance benchmark
        run_performance_benchmark()
        
        print("\n🎉 All Part B tests and demos completed successfully!")
        print("\nPart B is ready for integration with the rest of RA9!")
    else:
        print("\n❌ Tests failed. Please fix issues before proceeding.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
