"""
End-to-end integration tests for RA9 runtime
"""

import pytest
import time
from typing import Dict, Any

from ra9.api.gateway import app, QueryRequest
from ra9.runtime.orchestrator import Orchestrator
from ra9.memory.part_d.storage import ReflectiveStorage


def test_orchestrator_basic_flow():
    """Test basic orchestrator flow with deterministic results"""
    orchestrator = Orchestrator()
    
    result = orchestrator.handle_query(
        user_id="test_user",
        session_id="test_session", 
        text="What is the capital of France?",
        mode="concise",
        loop_depth=1,
        allow_memory_write=False
    )
    
    assert result is not None
    assert "jobId" in result
    assert "status" in result
    assert "final_score" in result
    assert "processing_time_ms" in result
    assert result["processing_time_ms"] > 0


def test_gateway_query_endpoint():
    """Test FastAPI gateway query endpoint"""
    from fastapi.testclient import TestClient
    
    client = TestClient(app)
    
    response = client.post("/api/v1/query", json={
        "text": "What is the capital of France?",
        "mode": "concise",
        "userId": "test_user"
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "jobId" in data
    assert "status" in data
    assert "final_score" in data


def test_replay_endpoint():
    """Test replay endpoint with stored reflective log"""
    from fastapi.testclient import TestClient
    
    client = TestClient(app)
    
    # First create a log entry
    orchestrator = Orchestrator()
    result = orchestrator.handle_query(
        user_id="test_user",
        session_id="test_session",
        text="Test query for replay",
        mode="concise"
    )
    
    # Get the event_id from the result
    if result and "jobId" in result:
        # Find the log entry
        reflective = ReflectiveStorage()
        logs = reflective.query_entries(limit=1)
        
        if logs:
            event_id = logs[0].event_id
            
            # Test replay endpoint
            response = client.post(f"/reflective/replay/{event_id}")
            assert response.status_code == 200
            data = response.json()
            assert "event_id" in data
            assert "job_id" in data


def test_trust_endpoint():
    """Test trust endpoint"""
    from fastapi.testclient import TestClient
    
    client = TestClient(app)
    
    # Test with non-existent agent
    response = client.get("/trust/nonexistent_agent")
    assert response.status_code == 404
    
    # Test with existing agent (if any)
    response = client.get("/trust/logic_v1")
    # Should either return 200 with data or 404 if no trust data exists
    assert response.status_code in [200, 404]


def test_metrics_endpoint():
    """Test metrics endpoint"""
    from fastapi.testclient import TestClient
    
    client = TestClient(app)
    
    response = client.get("/metrics")
    # Should return 200 with Prometheus metrics or 503 if not available
    assert response.status_code in [200, 503]


def test_deterministic_results():
    """Test that identical inputs produce identical results"""
    orchestrator = Orchestrator()
    
    # Run same query twice
    result1 = orchestrator.handle_query(
        user_id="test_user",
        session_id="test_session",
        text="What is 2+2?",
        mode="concise"
    )
    
    result2 = orchestrator.handle_query(
        user_id="test_user", 
        session_id="test_session",
        text="What is 2+2?",
        mode="concise"
    )
    
    # Results should be deterministic
    assert result1 is not None
    assert result2 is not None
    assert result1["final_score"] == result2["final_score"]
    assert result1["status"] == result2["status"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
