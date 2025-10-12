"""
Unit tests for Part B - Semantic Knowledge Base & Consolidation

Tests cover:
1. Canonical write/read operations
2. Consolidator functionality
3. Conflict handling
4. Semantic search fallback
5. Health endpoints and metrics
"""

import pytest
import tempfile
import os
import time
from unittest.mock import Mock, patch

from ra9.memory.part_b import (
    SemanticKB, SemanticEntry, SemanticCandidate,
    Consolidator, ConsolidationResult, EpisodicCluster,
    SemanticIndex
)


class TestSemanticKB:
    """Test cases for Semantic Knowledge Base."""
    
    @pytest.fixture
    def temp_db(self):
        """Create temporary database for testing."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    @pytest.fixture
    def semantic_kb(self, temp_db):
        """Create SemanticKB instance for testing."""
        return SemanticKB(db_path=temp_db)
    
    def test_put_and_get(self, semantic_kb):
        """Test basic put and get operations."""
        user_id = "test_user"
        canonical_key = "favorite_color"
        value = "red"
        confidence = 0.9
        sources = ["mem_1", "mem_2"]
        
        # Put a fact
        fact_id = semantic_kb.put(user_id, canonical_key, value, confidence, sources)
        assert fact_id is not None
        
        # Get the fact
        entry = semantic_kb.get(user_id, canonical_key)
        assert entry is not None
        assert entry.canonical_key == canonical_key
        assert entry.value == value
        assert entry.confidence == confidence
        assert entry.sources == sources
        assert entry.version == 1
        assert entry.user_id == user_id
    
    def test_versioning(self, semantic_kb):
        """Test versioning on updates."""
        user_id = "test_user"
        canonical_key = "favorite_color"
        
        # Put initial fact
        fact_id_1 = semantic_kb.put(user_id, canonical_key, "red", 0.9, ["mem_1"])
        entry_1 = semantic_kb.get(user_id, canonical_key)
        assert entry_1.version == 1
        
        # Update the fact
        fact_id_2 = semantic_kb.put(user_id, canonical_key, "blue", 0.8, ["mem_2"])
        entry_2 = semantic_kb.get(user_id, canonical_key)
        assert entry_2.version == 2
        assert entry_2.value == "blue"
        assert entry_2.confidence == 0.8
        assert fact_id_1 != fact_id_2
    
    def test_get_version_history(self, semantic_kb):
        """Test getting version history."""
        user_id = "test_user"
        canonical_key = "favorite_color"
        
        # Create multiple versions
        semantic_kb.put(user_id, canonical_key, "red", 0.9, ["mem_1"])
        semantic_kb.put(user_id, canonical_key, "blue", 0.8, ["mem_2"])
        semantic_kb.put(user_id, canonical_key, "green", 0.7, ["mem_3"])
        
        # Get version history
        history = semantic_kb.get_version_history(user_id, canonical_key)
        assert len(history) == 3
        assert history[0].value == "red"
        assert history[1].value == "blue"
        assert history[2].value == "green"
        assert history[0].version == 1
        assert history[1].version == 2
        assert history[2].version == 3
    
    def test_search_by_text(self, semantic_kb):
        """Test text-based search."""
        user_id = "test_user"
        
        # Add multiple facts
        semantic_kb.put(user_id, "favorite_color", "red", 0.9, ["mem_1"])
        semantic_kb.put(user_id, "favorite_food", "pizza", 0.8, ["mem_2"])
        semantic_kb.put(user_id, "location", "New York", 0.7, ["mem_3"])
        
        # Search for color-related facts
        results = semantic_kb.search_by_text(user_id, "color", k=5)
        assert len(results) >= 1
        assert any(r.canonical_key == "favorite_color" for r in results)
        
        # Search for food-related facts
        results = semantic_kb.search_by_text(user_id, "pizza", k=5)
        assert len(results) >= 1
        assert any(r.canonical_key == "favorite_food" for r in results)
    
    def test_delete(self, semantic_kb):
        """Test fact deletion."""
        user_id = "test_user"
        canonical_key = "favorite_color"
        
        # Put a fact
        semantic_kb.put(user_id, canonical_key, "red", 0.9, ["mem_1"])
        entry = semantic_kb.get(user_id, canonical_key)
        assert entry is not None
        
        # Delete the fact
        deleted = semantic_kb.delete(user_id, canonical_key)
        assert deleted is True
        
        # Verify deletion
        entry = semantic_kb.get(user_id, canonical_key)
        assert entry is None
    
    def test_get_all(self, semantic_kb):
        """Test getting all facts for a user."""
        user_id = "test_user"
        
        # Add multiple facts
        semantic_kb.put(user_id, "favorite_color", "red", 0.9, ["mem_1"])
        semantic_kb.put(user_id, "favorite_food", "pizza", 0.8, ["mem_2"])
        semantic_kb.put(user_id, "location", "New York", 0.7, ["mem_3"])
        
        # Get all facts
        all_facts = semantic_kb.get_all(user_id)
        assert len(all_facts) == 3
        
        # Verify all facts are present
        keys = {fact.canonical_key for fact in all_facts}
        assert keys == {"favorite_color", "favorite_food", "location"}
    
    def test_health(self, semantic_kb):
        """Test health endpoint."""
        user_id = "test_user"
        
        # Add some facts
        semantic_kb.put(user_id, "favorite_color", "red", 0.9, ["mem_1"])
        semantic_kb.put(user_id, "favorite_food", "pizza", 0.8, ["mem_2"])
        
        # Check health
        health = semantic_kb.health()
        assert health["status"] == "healthy"
        assert health["total_facts"] >= 2
        assert health["total_users"] >= 1
        assert health["total_keys"] >= 2


class TestConsolidator:
    """Test cases for Consolidator."""
    
    @pytest.fixture
    def consolidator(self):
        """Create Consolidator instance for testing."""
        return Consolidator(min_cluster_size=2, confidence_threshold=0.7)
    
    @pytest.fixture
    def sample_memories(self):
        """Create sample episodic memories for testing."""
        return [
            {
                "id": "mem_1",
                "text": "My favorite color is red",
                "event_type": "preference",
                "timestamp": int(time.time()) - 3600
            },
            {
                "id": "mem_2", 
                "text": "I love red colors",
                "event_type": "preference",
                "timestamp": int(time.time()) - 1800
            },
            {
                "id": "mem_3",
                "text": "Red is my favorite color",
                "event_type": "preference", 
                "timestamp": int(time.time()) - 900
            },
            {
                "id": "mem_4",
                "text": "I like pizza",
                "event_type": "preference",
                "timestamp": int(time.time()) - 7200
            },
            {
                "id": "mem_5",
                "text": "Pizza is my favorite food",
                "event_type": "preference",
                "timestamp": int(time.time()) - 5400
            }
        ]
    
    def test_extract_preferences(self, consolidator, sample_memories):
        """Test preference extraction from memories."""
        candidates = consolidator.extract_preferences(sample_memories)
        
        # Should extract color preference
        color_candidates = [c for c in candidates if c.canonical_key == "favorite_color"]
        assert len(color_candidates) >= 1
        
        color_candidate = color_candidates[0]
        assert color_candidate.value == "red"
        assert color_candidate.confidence > 0.7
        assert len(color_candidate.source_memory_ids) >= 2
        
        # Should extract food preference
        food_candidates = [c for c in candidates if "food" in c.canonical_key or "likes" in c.canonical_key]
        assert len(food_candidates) >= 1
    
    def test_extract_facts(self, consolidator):
        """Test fact extraction from memories."""
        fact_memories = [
            {
                "id": "mem_1",
                "text": "The sky is blue",
                "event_type": "fact",
                "timestamp": int(time.time()) - 3600
            },
            {
                "id": "mem_2",
                "text": "The sky is blue",
                "event_type": "fact", 
                "timestamp": int(time.time()) - 1800
            },
            {
                "id": "mem_3",
                "text": "The sky is blue",
                "event_type": "fact",
                "timestamp": int(time.time()) - 900
            }
        ]
        
        candidates = consolidator.extract_facts(fact_memories)
        assert len(candidates) >= 1
        
        sky_candidate = candidates[0]
        assert "sky" in sky_candidate.canonical_key
        assert sky_candidate.value == "blue"
        assert sky_candidate.confidence > 0.7
    
    def test_process_episodic_cluster(self, consolidator, sample_memories):
        """Test processing episodic cluster."""
        cluster = EpisodicCluster(
            cluster_id="test_cluster",
            memories=sample_memories,
            cluster_type="preference",
            created_at=int(time.time())
        )
        
        candidates = consolidator.process_episodic_cluster(cluster)
        assert len(candidates) >= 1
        
        # Should have color preference candidate
        color_candidates = [c for c in candidates if c.canonical_key == "favorite_color"]
        assert len(color_candidates) >= 1
    
    def test_consolidate(self, consolidator, sample_memories):
        """Test full consolidation process."""
        user_id = "test_user"
        
        result = consolidator.consolidate(user_id, sample_memories, auto_commit_threshold=0.9)
        
        assert result.user_id == user_id
        assert len(result.candidates) >= 1
        assert result.stats["total_memories"] == len(sample_memories)
        assert result.stats["candidates_generated"] >= 1
        
        # Check that high-confidence candidates are auto-committed
        high_conf_candidates = [c for c in result.candidates if c.confidence >= 0.9]
        assert len(result.auto_committed) >= len(high_conf_candidates)
    
    def test_health(self, consolidator):
        """Test health endpoint."""
        health = consolidator.health()
        assert health["status"] == "healthy"
        assert health["min_cluster_size"] == 2
        assert health["confidence_threshold"] == 0.7
        assert "preference_patterns" in health
        assert "fact_patterns" in health


class TestSemanticIndex:
    """Test cases for Semantic Index."""
    
    @pytest.fixture
    def temp_db(self):
        """Create temporary database for testing."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    @pytest.fixture
    def semantic_index(self, temp_db):
        """Create SemanticIndex instance for testing."""
        return SemanticIndex(db_path=temp_db)
    
    def test_index_and_search(self, semantic_index):
        """Test indexing and searching facts."""
        user_id = "test_user"
        
        # Index some facts
        semantic_index.index_fact("fact_1", "favorite_color", "red", user_id)
        semantic_index.index_fact("fact_2", "favorite_food", "pizza", user_id)
        semantic_index.index_fact("fact_3", "location", "New York", user_id)
        
        # Search for color-related facts
        results = semantic_index.search(user_id, "color", k=5)
        assert len(results) >= 1
        assert any(fact_id == "fact_1" for fact_id, score in results)
        
        # Search for food-related facts
        results = semantic_index.search(user_id, "pizza", k=5)
        assert len(results) >= 1
        assert any(fact_id == "fact_2" for fact_id, score in results)
    
    def test_remove_fact(self, semantic_index):
        """Test removing facts from index."""
        user_id = "test_user"
        
        # Index a fact
        semantic_index.index_fact("fact_1", "favorite_color", "red", user_id)
        
        # Search should find it
        results = semantic_index.search(user_id, "color", k=5)
        assert len(results) >= 1
        
        # Remove the fact
        removed = semantic_index.remove_fact("fact_1")
        assert removed is True
        
        # Search should not find it
        results = semantic_index.search(user_id, "color", k=5)
        assert len(results) == 0
    
    def test_rebuild_index(self, semantic_index):
        """Test rebuilding index."""
        user_id = "test_user"
        
        # Index some facts
        semantic_index.index_fact("fact_1", "favorite_color", "red", user_id)
        semantic_index.index_fact("fact_2", "favorite_food", "pizza", user_id)
        
        # Rebuild index
        count = semantic_index.rebuild_index(user_id)
        assert count == 2
        
        # Search should still work
        results = semantic_index.search(user_id, "color", k=5)
        assert len(results) >= 1
    
    def test_health(self, semantic_index):
        """Test health endpoint."""
        user_id = "test_user"
        
        # Index some facts
        semantic_index.index_fact("fact_1", "favorite_color", "red", user_id)
        
        # Check health
        health = semantic_index.health()
        assert health["status"] == "healthy"
        assert health["total_facts_indexed"] >= 1
        assert health["total_users"] >= 1
        assert "tfidf_available" in health


class TestIntegration:
    """Integration tests for Part B components."""
    
    @pytest.fixture
    def temp_db(self):
        """Create temporary database for testing."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    @pytest.fixture
    def temp_index_db(self):
        """Create temporary index database for testing."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        yield db_path
        os.unlink(db_path)
    
    def test_semantic_kb_with_index(self, temp_db, temp_index_db):
        """Test SemanticKB integration with SemanticIndex."""
        semantic_kb = SemanticKB(db_path=temp_db)
        semantic_index = SemanticIndex(db_path=temp_index_db)
        
        user_id = "test_user"
        
        # Add facts to KB
        fact_id_1 = semantic_kb.put(user_id, "favorite_color", "red", 0.9, ["mem_1"])
        fact_id_2 = semantic_kb.put(user_id, "favorite_food", "pizza", 0.8, ["mem_2"])
        
        # Index facts
        semantic_index.index_fact(fact_id_1, "favorite_color", "red", user_id)
        semantic_index.index_fact(fact_id_2, "favorite_food", "pizza", user_id)
        
        # Search using index
        results = semantic_index.search(user_id, "color", k=5)
        assert len(results) >= 1
        
        # Get fact details from KB
        fact_id, score = results[0]
        entry = semantic_kb.get(user_id, "favorite_color")
        assert entry is not None
        assert entry.fact_id == fact_id
    
    def test_consolidator_with_semantic_kb(self, temp_db):
        """Test Consolidator integration with SemanticKB."""
        semantic_kb = SemanticKB(db_path=temp_db)
        consolidator = Consolidator(min_cluster_size=2, confidence_threshold=0.7)
        
        user_id = "test_user"
        
        # Sample memories
        memories = [
            {
                "id": "mem_1",
                "text": "My favorite color is red",
                "event_type": "preference",
                "timestamp": int(time.time()) - 3600
            },
            {
                "id": "mem_2",
                "text": "I love red colors", 
                "event_type": "preference",
                "timestamp": int(time.time()) - 1800
            },
            {
                "id": "mem_3",
                "text": "Red is my favorite color",
                "event_type": "preference",
                "timestamp": int(time.time()) - 900
            }
        ]
        
        # Consolidate memories
        result = consolidator.consolidate(user_id, memories, auto_commit_threshold=0.8)
        
        # Store high-confidence candidates in KB
        for candidate in result.candidates:
            if candidate.confidence >= 0.8:
                fact_id = semantic_kb.put(
                    user_id, 
                    candidate.canonical_key, 
                    candidate.value, 
                    candidate.confidence, 
                    candidate.source_memory_ids
                )
                assert fact_id is not None
        
        # Verify facts are stored
        entry = semantic_kb.get(user_id, "favorite_color")
        assert entry is not None
        assert entry.value == "red"
        assert entry.confidence > 0.7


if __name__ == "__main__":
    pytest.main([__file__])
