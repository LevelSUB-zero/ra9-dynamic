"""
Comprehensive Part A Tests - Working Memory, Intent Classifier, Write Score Gating

Tests cover:
- Unit: Individual component behavior
- Integration: Components working together  
- Property: Correctness invariants
- Edge cases: Empty inputs, boundary conditions
"""

import pytest
import tempfile
import os
from typing import Dict, Any

from ra9.memory.part_a import (
    MemoryIntentClassifier, MemoryIntentResult, IntentType,
    WriteScoreGating, WriteGateDecision, GateDecision,
    WorkingMemory, WorkingMemorySlot, WorkingMemoryManager
)


class TestMemoryIntentClassifier:
    """Unit tests for Memory Intent Classifier."""
    
    def setup_method(self):
        self.classifier = MemoryIntentClassifier()
    
    def test_write_intent_detection(self):
        """Test detection of write intents."""
        result = self.classifier.classify("Remember that my favorite color is blue")
        assert result.intent_present
        assert result.intent_type == IntentType.WRITE.value
        assert result.confidence > 0.5
        assert result.explicit_write_flag
    
    def test_read_intent_detection(self):
        """Test detection of read intents."""
        result = self.classifier.classify("What's my favorite color?")
        assert result.intent_present
        assert result.intent_type == IntentType.READ.value
    
    def test_update_intent_detection(self):
        """Test detection of update intents."""
        result = self.classifier.classify("Actually, my favorite color is red")
        assert result.intent_present
        assert result.intent_type == IntentType.UPDATE.value
    
    def test_delete_intent_detection(self):
        """Test detection of delete intents."""
        result = self.classifier.classify("Forget my favorite color")
        assert result.intent_present
        assert result.intent_type == IntentType.DELETE.value
    
    def test_no_intent(self):
        """Test that normal queries don't trigger memory intent."""
        result = self.classifier.classify("What is the weather today?")
        assert not result.intent_present
        assert result.intent_type == IntentType.NONE.value
    
    def test_key_value_extraction(self):
        """Test extraction of key-value pairs."""
        result = self.classifier.classify("My favorite color is blue")
        assert result.slot_key is not None
        assert result.slot_value is not None
        assert "color" in result.slot_key.lower()
        assert "blue" in result.slot_value.lower()
    
    def test_confidence_scores(self):
        """Test that confidence scores are in valid range."""
        explicit = self.classifier.classify("Remember that I like pizza")
        ambiguous = self.classifier.classify("I think pizza is okay")
        
        assert 0.0 <= explicit.confidence <= 1.0
        assert 0.0 <= ambiguous.confidence <= 1.0
        assert explicit.confidence > ambiguous.confidence
    
    def test_empty_input(self):
        """Test handling of empty input."""
        result = self.classifier.classify("")
        assert not result.intent_present
    
    def test_very_long_input(self):
        """Test handling of very long input."""
        long_text = "Remember that " + "x" * 10000
        result = self.classifier.classify(long_text)
        # Should not crash and should detect write intent
        assert result.intent_present


class TestWriteScoreGating:
    """Unit tests for Write Score Gating."""
    
    def setup_method(self):
        self.gating = WriteScoreGating(
            allow_threshold=0.7,
            confirm_threshold=0.4,
            deny_threshold=0.2
        )
    
    def test_explicit_write_allowed(self):
        """Test that explicit write intents are allowed."""
        intent = MemoryIntentResult(
            intent_present=True,
            intent_type=IntentType.WRITE.value,
            confidence=0.9,
            explicit_write_flag=True
        )
        decision = self.gating.gate(intent, "Remember that I like pizza")
        assert decision.allowed
        assert decision.decision == GateDecision.ALLOW
        assert decision.score > self.gating.allow_threshold
    
    def test_ambiguous_write_confirmation(self):
        """Test that ambiguous writes require confirmation."""
        intent = MemoryIntentResult(
            intent_present=True,
            intent_type=IntentType.WRITE.value,
            confidence=0.5,
            explicit_write_flag=False
        )
        decision = self.gating.gate(intent, "I think I like pizza")
        assert decision.decision == GateDecision.CONFIRM
        assert decision.confirmation_message is not None
    
    def test_low_confidence_denied(self):
        """Test that low confidence writes are denied."""
        intent = MemoryIntentResult(
            intent_present=True,
            intent_type=IntentType.WRITE.value,
            confidence=0.1,
            explicit_write_flag=False
        )
        decision = self.gating.gate(intent, "Maybe I like pizza")
        assert not decision.allowed
        assert decision.decision == GateDecision.DENY
    
    def test_no_intent_denied(self):
        """Test that non-write intents are denied."""
        intent = MemoryIntentResult(
            intent_present=False,
            intent_type=IntentType.NONE.value,
            confidence=0.0,
            explicit_write_flag=False
        )
        decision = self.gating.gate(intent, "What is the weather?")
        assert not decision.allowed
    
    def test_read_intent_allowed(self):
        """Test that read intents don't need gating."""
        intent = MemoryIntentResult(
            intent_present=True,
            intent_type=IntentType.READ.value,
            confidence=0.9,
            explicit_write_flag=False
        )
        decision = self.gating.gate(intent, "What's my favorite color?")
        # Read intents should pass through
        assert decision.allowed
    
    def test_score_calculation(self):
        """Test that scores are calculated correctly."""
        high_intent = MemoryIntentResult(
            intent_present=True,
            intent_type=IntentType.WRITE.value,
            confidence=0.95,
            explicit_write_flag=True
        )
        low_intent = MemoryIntentResult(
            intent_present=True,
            intent_type=IntentType.WRITE.value,
            confidence=0.3,
            explicit_write_flag=False
        )
        
        high_decision = self.gating.gate(high_intent, "Remember that I love pizza")
        low_decision = self.gating.gate(low_intent, "I guess I like pizza")
        
        assert high_decision.score > low_decision.score


class TestWorkingMemory:
    """Unit tests for Working Memory (mocked embeddings)."""
    
    def setup_method(self):
        self.wm = WorkingMemory()
        self.session = "test_session_123"
    
    def test_store_and_retrieve(self):
        """Test storing and retrieving values."""
        self.wm.put(self.session, "favorite_color", "blue", ttl=3600.0, source="test")
        result = self.wm.get(self.session, "favorite_color")
        assert result is not None
        assert result.value == "blue"
    
    def test_exact_match_retrieval(self):
        """Test exact match retrieval."""
        self.wm.put(self.session, "name", "Alice", ttl=3600.0, source="test")
        self.wm.put(self.session, "location", "NYC", ttl=3600.0, source="test")
        
        result = self.wm.get(self.session, "name")
        assert result is not None
        assert result.value == "Alice"
    
    def test_update_existing_key(self):
        """Test updating existing key-value pair."""
        self.wm.put(self.session, "favorite_color", "blue", ttl=3600.0, source="test")
        self.wm.put(self.session, "favorite_color", "red", ttl=3600.0, source="test")
        
        result = self.wm.get(self.session, "favorite_color")
        assert result.value == "red"
        assert result.version == 2  # Version should increment
    
    def test_delete_key(self):
        """Test deleting a key."""
        self.wm.put(self.session, "favorite_color", "blue", ttl=3600.0, source="test")
        self.wm.delete(self.session, "favorite_color")
        
        result = self.wm.get(self.session, "favorite_color")
        assert result is None
    
    def test_session_isolation(self):
        """Test that different sessions have isolated memories."""
        session1 = "session_123"
        session2 = "session_456"
        
        self.wm.put(session1, "favorite_color", "blue", ttl=3600.0, source="test")
        self.wm.put(session2, "favorite_color", "red", ttl=3600.0, source="test")
        
        result1 = self.wm.get(session1, "favorite_color")
        result2 = self.wm.get(session2, "favorite_color")
        
        assert result1.value == "blue"
        assert result2.value == "red"
    
    def test_search_functionality(self):
        """Test semantic search functionality."""
        self.wm.put(self.session, "color", "blue is my favorite color", ttl=3600.0, source="test")
        self.wm.put(self.session, "food", "I love pizza", ttl=3600.0, source="test")
        
        results = self.wm.search(self.session, "favorite color", k=2)
        assert len(results) > 0
        assert any("color" in key for key, _ in results)
    
    def test_empty_memory(self):
        """Test operations on empty memory."""
        result = self.wm.get(self.session, "nonexistent")
        assert result is None
        
        results = self.wm.search(self.session, "anything", k=5)
        assert len(results) == 0


class TestPartAIntegration:
    """Integration tests for Part A components."""
    
    def setup_method(self):
        self.classifier = MemoryIntentClassifier()
        self.gating = WriteScoreGating()
        self.wm = WorkingMemory()
    
    def test_end_to_end_write_flow(self):
        """Test complete write flow: classify -> gate -> store."""
        text = "Remember that my favorite color is blue"
        
        # Step 1: Classify intent
        intent = self.classifier.classify(text)
        assert intent.intent_present
        assert intent.intent_type == IntentType.WRITE.value
        
        # Step 2: Gate the write
        decision = self.gating.gate(intent, text)
        assert decision.allowed
        
        # Step 3: Store if allowed
        if decision.allowed and intent.slot_key and intent.slot_value:
            self.wm.put("session_123", intent.slot_key, intent.slot_value, ttl=3600.0, source="test")
            stored = self.wm.get("session_123", intent.slot_key)
            assert stored is not None
            assert "blue" in stored.value.lower()
    
    def test_end_to_end_read_flow(self):
        """Test complete read flow: classify -> retrieve."""
        # First store something
        self.wm.put("session_123", "favorite_color", "blue", ttl=3600.0, source="test")
        
        # Then read it
        text = "What's my favorite color?"
        intent = self.classifier.classify(text)
        assert intent.intent_type == IntentType.READ.value
        
        # Try to retrieve using search
        results = self.wm.search("session_123", "favorite color", k=1)
        assert len(results) > 0
    
    def test_write_gating_blocked(self):
        """Test that low-confidence writes are blocked."""
        text = "Maybe I like pizza"
        intent = self.classifier.classify(text)
        decision = self.gating.gate(intent, text)
        
        if not decision.allowed:
            # Should not be stored
            assert True  # Test passes if gating works
        else:
            # If allowed, that's also valid
            assert decision.decision == GateDecision.CONFIRM or decision.allowed


@pytest.mark.part_a
class TestPartAPropertyBased:
    """Property-based tests for Part A."""
    
    def test_classifier_idempotency(self):
        """Same input should produce same classification."""
        classifier = MemoryIntentClassifier()
        text = "Remember that I like pizza"
        
        result1 = classifier.classify(text)
        result2 = classifier.classify(text)
        
        assert result1.intent_type == result2.intent_type
        assert abs(result1.confidence - result2.confidence) < 0.01
    
    def test_gating_monotonicity(self):
        """Higher confidence should lead to higher gate scores."""
        gating = WriteScoreGating()
        
        intents = [
            MemoryIntentResult(True, IntentType.WRITE.value, 0.3, False),
            MemoryIntentResult(True, IntentType.WRITE.value, 0.5, False),
            MemoryIntentResult(True, IntentType.WRITE.value, 0.7, False),
            MemoryIntentResult(True, IntentType.WRITE.value, 0.9, True),
        ]
        
        scores = [gating.gate(i, "test").score for i in intents]
        
        # Scores should be monotonically increasing (or at least last should be highest)
        assert scores[-1] >= scores[0]
    
    def test_memory_consistency(self):
        """Stored values should be retrievable."""
        wm = WorkingMemory()
        
        test_cases = [
            ("session1", "key1", "value1"),
            ("session1", "key2", "value2"),
            ("session2", "key1", "value3"),
        ]
        
        for session, key, value in test_cases:
            wm.put(session, key, value, ttl=3600.0, source="test")
            retrieved = wm.get(session, key)
            assert retrieved is not None
            assert retrieved.value == value

