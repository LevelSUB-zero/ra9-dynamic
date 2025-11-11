"""
Part B Tests - Semantic Knowledge Base (No Heavy Dependencies)

Tests SemanticKB core functionality.
Uses direct imports to bypass __init__.py dependency chain.
"""

import sys
import importlib.util
import pathlib
import pytest
import tempfile
import os

# Direct imports to bypass __init__.py dependency chain
part_b_dir = pathlib.Path(__file__).parent.parent.parent / "ra9" / "memory" / "part_b"

# Import semantic KB
spec_kb = importlib.util.spec_from_file_location(
    "semantic_kb",
    part_b_dir / "semantic_kb.py"
)
kb_module = importlib.util.module_from_spec(spec_kb)
spec_kb.loader.exec_module(kb_module)

SemanticKB = kb_module.SemanticKB
SemanticEntry = kb_module.SemanticEntry


@pytest.mark.part_b
class TestSemanticKB:
    """Unit tests for Semantic Knowledge Base."""
    
    def setup_method(self):
        """Create temporary database for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_semantic_kb.db")
        self.kb = SemanticKB(db_path=self.db_path)
    
    def teardown_method(self):
        """Clean up temporary database."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_put_and_get(self):
        """Test storing and retrieving semantic facts."""
        fact_id = self.kb.put(
            user_id="user_123",
            canonical_key="favorite_color",
            value="blue",
            confidence=0.9,
            sources=["memory_1", "memory_2"]
        )
        
        assert fact_id is not None
        
        entry = self.kb.get("user_123", "favorite_color")
        assert entry is not None
        assert entry.value == "blue"
        assert entry.confidence == 0.9
        assert len(entry.sources) == 2
        assert entry.version == 1
    
    def test_update_existing_key(self):
        """Test updating existing semantic fact."""
        # Create initial entry
        self.kb.put(
            user_id="user_123",
            canonical_key="favorite_color",
            value="blue",
            confidence=0.9,
            sources=["memory_1"]
        )
        
        # Update it
        fact_id = self.kb.put(
            user_id="user_123",
            canonical_key="favorite_color",
            value="red",
            confidence=0.95,
            sources=["memory_2"]
        )
        
        entry = self.kb.get("user_123", "favorite_color")
        assert entry.value == "red"
        assert entry.confidence == 0.95
        assert entry.version == 2  # Version should increment
    
    def test_get_nonexistent_key(self):
        """Test retrieving nonexistent key."""
        entry = self.kb.get("user_123", "nonexistent_key")
        assert entry is None
    
    def test_user_isolation(self):
        """Test that different users have isolated facts."""
        self.kb.put(
            user_id="user_123",
            canonical_key="favorite_color",
            value="blue",
            confidence=0.9,
            sources=["memory_1"]
        )
        
        self.kb.put(
            user_id="user_456",
            canonical_key="favorite_color",
            value="red",
            confidence=0.9,
            sources=["memory_2"]
        )
        
        entry1 = self.kb.get("user_123", "favorite_color")
        entry2 = self.kb.get("user_456", "favorite_color")
        
        assert entry1.value == "blue"
        assert entry2.value == "red"
    
    def test_search_by_text(self):
        """Test text-based search."""
        self.kb.put(
            user_id="user_123",
            canonical_key="favorite_color",
            value="blue",
            confidence=0.9,
            sources=["memory_1"]
        )
        
        self.kb.put(
            user_id="user_123",
            canonical_key="favorite_food",
            value="pizza",
            confidence=0.8,
            sources=["memory_2"]
        )
        
        results = self.kb.search_by_text("user_123", "blue", k=5)
        assert len(results) > 0
        assert any("blue" in r.value.lower() for r in results)
    
    def test_get_all(self):
        """Test retrieving all facts for a user."""
        self.kb.put(
            user_id="user_123",
            canonical_key="favorite_color",
            value="blue",
            confidence=0.9,
            sources=["memory_1"]
        )
        
        self.kb.put(
            user_id="user_123",
            canonical_key="favorite_food",
            value="pizza",
            confidence=0.8,
            sources=["memory_2"]
        )
        
        all_entries = self.kb.get_all("user_123")
        assert len(all_entries) == 2
        assert any(e.canonical_key == "favorite_color" for e in all_entries)
        assert any(e.canonical_key == "favorite_food" for e in all_entries)
    
    def test_delete_key(self):
        """Test deleting a semantic fact."""
        self.kb.put(
            user_id="user_123",
            canonical_key="favorite_color",
            value="blue",
            confidence=0.9,
            sources=["memory_1"]
        )
        
        deleted = self.kb.delete("user_123", "favorite_color")
        assert deleted
        
        entry = self.kb.get("user_123", "favorite_color")
        assert entry is None
    
    def test_delete_nonexistent_key(self):
        """Test deleting nonexistent key."""
        deleted = self.kb.delete("user_123", "nonexistent_key")
        assert not deleted
    
    def test_confidence_scoring(self):
        """Test that confidence scores are preserved."""
        self.kb.put(
            user_id="user_123",
            canonical_key="low_confidence",
            value="test",
            confidence=0.3,
            sources=["memory_1"]
        )
        
        self.kb.put(
            user_id="user_123",
            canonical_key="high_confidence",
            value="test",
            confidence=0.9,
            sources=["memory_2"]
        )
        
        low_entry = self.kb.get("user_123", "low_confidence")
        high_entry = self.kb.get("user_123", "high_confidence")
        
        assert low_entry.confidence == 0.3
        assert high_entry.confidence == 0.9
    
    def test_sources_tracking(self):
        """Test that sources are tracked correctly."""
        fact_id = self.kb.put(
            user_id="user_123",
            canonical_key="test_key",
            value="test_value",
            confidence=0.9,
            sources=["source_1", "source_2", "source_3"]
        )
        
        entry = self.kb.get("user_123", "test_key")
        assert len(entry.sources) == 3
        assert "source_1" in entry.sources
        assert "source_2" in entry.sources
        assert "source_3" in entry.sources
    
    def test_version_incrementing(self):
        """Test that versions increment on updates."""
        self.kb.put(
            user_id="user_123",
            canonical_key="test_key",
            value="value1",
            confidence=0.9,
            sources=["source_1"]
        )
        
        entry1 = self.kb.get("user_123", "test_key")
        assert entry1.version == 1
        
        self.kb.put(
            user_id="user_123",
            canonical_key="test_key",
            value="value2",
            confidence=0.9,
            sources=["source_2"]
        )
        
        entry2 = self.kb.get("user_123", "test_key")
        assert entry2.version == 2
        
        self.kb.put(
            user_id="user_123",
            canonical_key="test_key",
            value="value3",
            confidence=0.9,
            sources=["source_3"]
        )
        
        entry3 = self.kb.get("user_123", "test_key")
        assert entry3.version == 3
    
    def test_health_check(self):
        """Test health check functionality."""
        health = self.kb.health()
        assert "status" in health
        assert "total_facts" in health or "entries_count" in health
        assert health["status"] in ["healthy", "degraded", "unhealthy"]


@pytest.mark.part_b
class TestSemanticKBPropertyBased:
    """Property-based tests for SemanticKB."""
    
    def setup_method(self):
        """Create temporary database for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_semantic_kb.db")
        self.kb = SemanticKB(db_path=self.db_path)
    
    def teardown_method(self):
        """Clean up temporary database."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_put_get_idempotency(self):
        """Same put operation should produce retrievable entry."""
        user_id = "user_123"
        key = "test_key"
        value = "test_value"
        
        fact_id = self.kb.put(
            user_id=user_id,
            canonical_key=key,
            value=value,
            confidence=0.9,
            sources=["source_1"]
        )
        
        # Retrieve multiple times - should get same result
        entry1 = self.kb.get(user_id, key)
        entry2 = self.kb.get(user_id, key)
        
        assert entry1.value == entry2.value
        assert entry1.confidence == entry2.confidence
        assert entry1.version == entry2.version
    
    def test_version_monotonicity(self):
        """Versions should only increase, never decrease."""
        user_id = "user_123"
        key = "test_key"
        
        versions = []
        for i in range(5):
            self.kb.put(
                user_id=user_id,
                canonical_key=key,
                value=f"value_{i}",
                confidence=0.9,
                sources=[f"source_{i}"]
            )
            entry = self.kb.get(user_id, key)
            versions.append(entry.version)
        
        # Versions should be monotonically increasing
        assert versions == sorted(versions)
        assert versions[-1] == 5

