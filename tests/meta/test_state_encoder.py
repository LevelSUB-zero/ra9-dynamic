"""
Unit tests for StateEncoder
"""

import pytest
import numpy as np

from ra9.meta.smartnn.state_encoder import StateEncoder


def test_state_encoder_basic():
    """Test basic state encoding"""
    encoder = StateEncoder()
    
    state = {
        "query": "whats my name?",
        "context": {
            "_internal_hits": [
                {"score": 0.8, "content": "test"},
                {"score": 0.6, "content": "test2"}
            ],
            "memory_snapshot_hash": "abc123"
        },
        "mode": "concise"
    }
    
    features = encoder.encode(**state)
    
    assert isinstance(features, np.ndarray)
    assert features.dtype == np.float32
    assert len(features) == encoder.get_feature_dim()
    assert np.all(np.isfinite(features)), "All features should be finite"


def test_state_encoder_dimension():
    """Test that feature dimension is consistent"""
    encoder = StateEncoder()
    expected_dim = encoder.get_feature_dim()
    
    # Test with different queries
    queries = ["hi", "what is the meaning of life?", "calculate 2+2"]
    
    for query in queries:
        state = {
            "query": query,
            "context": {"_internal_hits": []},
            "mode": "concise"
        }
        features = encoder.encode(**state)
        assert len(features) == expected_dim, f"Dimension mismatch for query: {query}"


def test_state_encoder_query_features():
    """Test query-specific feature extraction"""
    encoder = StateEncoder()
    
    # Question query
    state_q = {
        "query": "what is my name?",
        "context": {"_internal_hits": []},
        "mode": "concise"
    }
    features_q = encoder.encode(**state_q)
    
    # Statement query
    state_s = {
        "query": "my name is Alice",
        "context": {"_internal_hits": []},
        "mode": "concise"
    }
    features_s = encoder.encode(**state_s)
    
    # Features should differ
    assert not np.allclose(features_q, features_s), "Different queries should produce different features"


def test_state_encoder_memory_features():
    """Test memory feature extraction"""
    encoder = StateEncoder()
    
    # With memory hits
    state_with_memory = {
        "query": "test",
        "context": {
            "_internal_hits": [
                {"score": 0.9},
                {"score": 0.7},
                {"score": 0.5}
            ]
        },
        "mode": "concise"
    }
    features_with = encoder.encode(**state_with_memory)
    
    # Without memory hits
    state_no_memory = {
        "query": "test",
        "context": {"_internal_hits": []},
        "mode": "concise"
    }
    features_without = encoder.encode(**state_no_memory)
    
    # Memory features should differ
    assert not np.allclose(features_with, features_without), "Memory hits should affect features"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

