"""
Comprehensive tests for Part A - Fast Intent Detection & Working Memory

Tests all components of Part A with unit tests, integration tests, and edge cases.
"""

import pytest
import time
import json
from unittest.mock import Mock, patch
from typing import Dict, Any

from ra9.memory.part_a import (
    MemoryIntentClassifier, MemoryIntentResult, IntentType,
    WorkingMemory, WorkingMemorySlot, WorkingMemoryManager,
    WriteScoreGating, WriteGateDecision, GateDecision
)


class TestMemoryIntentClassifier:
    """Test cases for Memory Intent Classifier (MIC)."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mic = MemoryIntentClassifier(confidence_threshold=0.7)

    def test_explicit_write_intent(self):
        """Test detection of explicit write intents."""
        test_cases = [
            ("Remember that my favorite color is red", True, "write", 0.95),
            ("Save this: I like pizza", True, "write", 0.95),
            ("Store my name as John", True, "write", 0.95),
            ("Note that I work at Google", True, "write", 0.95),
        ]
        
        for text, expected_present, expected_type, expected_confidence in test_cases:
            result = self.mic.classify(text)
            assert result.intent_present == expected_present
            assert result.intent_type == expected_type
            assert result.confidence >= expected_confidence
            assert result.explicit_write_flag == True

    def test_read_intent_detection(self):
        """Test detection of read intents."""
        test_cases = [
            ("What's my favorite color?", True, "read", 0.9),
            ("Do you remember my name?", True, "read", 0.9),
            ("What did I tell you about work?", True, "read", 0.9),
            ("Tell me about my preferences", True, "read", 0.9),
        ]
        
        for text, expected_present, expected_type, expected_confidence in test_cases:
            result = self.mic.classify(text)
            assert result.intent_present == expected_present
            assert result.intent_type == expected_type
            assert result.confidence >= expected_confidence
            assert result.explicit_write_flag == False

    def test_key_value_extraction(self):
        """Test extraction of key-value pairs."""
        test_cases = [
            ("My favorite color is blue", "favorite_color", "blue"),
            ("My name is Alice", "name", "Alice"),
            ("I live in New York", "location", "New York"),
            ("My email is alice@example.com", "email", "alice@example.com"),
        ]
        
        for text, expected_key, expected_value in test_cases:
            result = self.mic.classify(text)
            assert result.slot_key == expected_key
            assert result.slot_value == expected_value

    def test_update_intent_detection(self):
        """Test detection of update intents."""
        test_cases = [
            ("Change my favorite color to green", "update", True),
            ("Actually, my name is Bob", "update", True),
            ("No, I live in Boston", "update", True),
        ]
        
        for text, expected_type, expected_confirmation in test_cases:
            result = self.mic.classify(text)
            assert result.intent_type == expected_type
            assert result.confirmation_required == expected_confirmation

    def test_delete_intent_detection(self):
        """Test detection of delete intents."""
        test_cases = [
            ("Forget my favorite color", "delete", True),
            ("Delete my name", "delete", True),
            ("Clear my location", "delete", True),
        ]
        
        for text, expected_type, expected_confirmation in test_cases:
            result = self.mic.classify(text)
            assert result.intent_type == expected_type
            assert result.confirmation_required == expected_confirmation

    def test_no_intent_detection(self):
        """Test detection of non-memory intents."""
        test_cases = [
            "Tell me how to cook rice",
            "What's the weather like?",
            "Hello there",
            "How are you doing?",
        ]
        
        for text in test_cases:
            result = self.mic.classify(text)
            assert result.intent_present == False or result.intent_type == "none"
            assert result.confidence < self.mic.confidence_threshold

    def test_entity_extraction(self):
        """Test extraction of named entities."""
        text = "My email is alice@example.com and my phone is +1-555-123-4567"
        result = self.mic.classify(text)
        
        assert result.extracted_entities is not None
        assert "email" in result.extracted_entities
        assert "phone" in result.extracted_entities
        assert result.extracted_entities["email"] == "alice@example.com"

    def test_confidence_threshold(self):
        """Test confidence threshold filtering."""
        # Test with high threshold
        mic_high = MemoryIntentClassifier(confidence_threshold=0.95)
        result = mic_high.classify("Remember that my favorite color is red")
        assert result.intent_present == True  # Should still pass for explicit writes
        
        # Test with low threshold
        mic_low = MemoryIntentClassifier(confidence_threshold=0.1)
        result = mic_low.classify("Maybe I like pizza")
        assert result.intent_present == True  # Should pass with low threshold

    def test_health_status(self):
        """Test health status reporting."""
        health = self.mic.health()
        assert health["status"] == "healthy"
        assert "confidence_threshold" in health
        assert "supported_keys" in health
        assert "patterns_loaded" in health


class TestWorkingMemory:
    """Test cases for Working Memory."""

    def setup_method(self):
        """Set up test fixtures."""
        self.wm = WorkingMemory(max_sessions=10, max_slots_per_session=5)

    def test_basic_put_get(self):
        """Test basic put and get operations."""
        session = "test_session"
        key = "favorite_color"
        value = "blue"
        ttl = 60.0
        
        # Put a slot
        success = self.wm.put(session, key, value, ttl)
        assert success == True
        
        # Get the slot
        slot = self.wm.get(session, key)
        assert slot is not None
        assert slot.value == value
        assert slot.slot_id == key
        assert slot.source == "router"  # default source

    def test_ttl_expiration(self):
        """Test TTL expiration behavior."""
        session = "test_session"
        key = "temp_data"
        value = "temporary"
        ttl = 0.1  # Very short TTL
        
        # Put a slot
        self.wm.put(session, key, value, ttl)
        
        # Should be available immediately
        slot = self.wm.get(session, key)
        assert slot is not None
        assert slot.value == value
        
        # Wait for expiration
        time.sleep(0.15)
        
        # Should be expired now
        slot = self.wm.get(session, key)
        assert slot is None

    def test_version_increment(self):
        """Test version increment on updates."""
        session = "test_session"
        key = "counter"
        value1 = "first"
        value2 = "second"
        ttl = 60.0
        
        # First put
        self.wm.put(session, key, value1, ttl)
        slot1 = self.wm.get(session, key)
        assert slot1.version == 1
        
        # Second put (update)
        self.wm.put(session, key, value2, ttl)
        slot2 = self.wm.get(session, key)
        assert slot2.version == 2
        assert slot2.value == value2

    def test_search_functionality(self):
        """Test search functionality."""
        session = "test_session"
        
        # Add multiple slots
        self.wm.put(session, "favorite_color", "blue", 60.0)
        self.wm.put(session, "favorite_food", "pizza", 60.0)
        self.wm.put(session, "name", "Alice", 60.0)
        
        # Search for color-related content
        results = self.wm.search(session, "color blue", k=2)
        assert len(results) > 0
        assert any(key == "favorite_color" for key, score in results)
        
        # Search for food-related content
        results = self.wm.search(session, "food pizza", k=2)
        assert len(results) > 0
        assert any(key == "favorite_food" for key, score in results)

    def test_delete_operation(self):
        """Test delete operation."""
        session = "test_session"
        key = "to_delete"
        value = "will be deleted"
        ttl = 60.0
        
        # Put a slot
        self.wm.put(session, key, value, ttl)
        assert self.wm.get(session, key) is not None
        
        # Delete the slot
        deleted = self.wm.delete(session, key)
        assert deleted == True
        
        # Should be gone
        assert self.wm.get(session, key) is None

    def test_clear_session(self):
        """Test clearing entire session."""
        session = "test_session"
        
        # Add multiple slots
        self.wm.put(session, "key1", "value1", 60.0)
        self.wm.put(session, "key2", "value2", 60.0)
        self.wm.put(session, "key3", "value3", 60.0)
        
        # Clear session
        cleared = self.wm.clear_session(session)
        assert cleared == 3
        
        # All slots should be gone
        assert self.wm.get(session, "key1") is None
        assert self.wm.get(session, "key2") is None
        assert self.wm.get(session, "key3") is None

    def test_session_isolation(self):
        """Test that sessions are isolated."""
        session1 = "session1"
        session2 = "session2"
        key = "shared_key"
        
        # Put different values in different sessions
        self.wm.put(session1, key, "value1", 60.0)
        self.wm.put(session2, key, "value2", 60.0)
        
        # Values should be different
        slot1 = self.wm.get(session1, key)
        slot2 = self.wm.get(session2, key)
        
        assert slot1.value == "value1"
        assert slot2.value == "value2"

    def test_limits_enforcement(self):
        """Test enforcement of session and slot limits."""
        wm = WorkingMemory(max_sessions=2, max_slots_per_session=2)
        
        # Add slots to first session
        wm.put("session1", "key1", "value1", 60.0)
        wm.put("session1", "key2", "value2", 60.0)
        wm.put("session1", "key3", "value3", 60.0)  # Should trigger limit
        
        # Should only have 2 slots
        slots = wm.list_slots("session1")
        assert len(slots) <= 2
        
        # Add more sessions to test session limit
        wm.put("session2", "key1", "value1", 60.0)
        wm.put("session3", "key1", "value1", 60.0)  # Should trigger session limit
        
        # Should have at most 2 sessions
        health = wm.health()
        assert health["active_sessions"] <= 2

    def test_metadata_handling(self):
        """Test metadata handling."""
        session = "test_session"
        key = "with_meta"
        value = "test_value"
        meta = {"source": "test", "importance": 0.8}
        ttl = 60.0
        
        # Put with metadata
        self.wm.put(session, key, value, ttl, source="test_source", meta=meta)
        
        # Get and check metadata
        slot = self.wm.get(session, key)
        assert slot.meta == meta
        assert slot.source == "test_source"

    def test_health_status(self):
        """Test health status reporting."""
        # Add some data
        self.wm.put("session1", "key1", "value1", 60.0)
        self.wm.put("session2", "key2", "value2", 60.0)
        
        health = self.wm.health()
        assert health["status"] == "healthy"
        assert health["active_sessions"] >= 0
        assert health["total_slots"] >= 0
        assert "memory_usage_mb" in health


class TestWriteScoreGating:
    """Test cases for Write Score Gating."""

    def setup_method(self):
        """Set up test fixtures."""
        self.gating = WriteScoreGating()

    def test_explicit_bypass(self):
        """Test explicit bypass functionality."""
        decision = self.gating.evaluate("Remember that my favorite color is red", explicit=True)
        
        assert decision.allowed == True
        assert decision.decision == GateDecision.ALLOW
        assert decision.reason == "explicit_bypass"
        assert decision.score == 1.0
        assert decision.confidence == 1.0

    def test_high_score_allow(self):
        """Test high score allowing."""
        test_cases = [
            "Remember that my favorite color is blue",
            "Save this: I like pizza",
            "My name is Alice",
        ]
        
        for text in test_cases:
            decision = self.gating.evaluate(text)
            assert decision.decision == GateDecision.ALLOW
            assert decision.allowed == True
            assert decision.score >= self.gating.allow_threshold

    def test_mid_score_confirmation(self):
        """Test mid-score confirmation prompts."""
        test_cases = [
            "I think my favorite color might be green",
            "Maybe I like coffee",
        ]
        
        for text in test_cases:
            decision = self.gating.evaluate(text)
            assert decision.decision == GateDecision.CONFIRM
            assert decision.allowed == False
            assert decision.confirmation_message is not None
            assert self.gating.confirm_threshold <= decision.score < self.gating.allow_threshold

    def test_low_score_deny(self):
        """Test low score denial."""
        test_cases = [
            "The weather is nice today",
            "Hello there",
            "How are you?",
        ]
        
        for text in test_cases:
            decision = self.gating.evaluate(text)
            assert decision.decision == GateDecision.DENY
            assert decision.allowed == False
            assert decision.score < self.gating.confirm_threshold

    def test_privacy_penalty(self):
        """Test privacy penalty application."""
        # Text with privacy-sensitive information
        text = "My SSN is 123-45-6789 and my phone is 555-123-4567"
        decision = self.gating.evaluate(text)
        
        # Should have privacy penalty
        assert decision.score < 0.5  # Should be lower due to privacy penalty

    def test_uncertainty_penalty(self):
        """Test uncertainty penalty application."""
        text = "I think maybe my favorite color is blue"
        decision = self.gating.evaluate(text)
        
        # Should have uncertainty penalty
        assert decision.score < 0.7  # Should be lower due to uncertainty

    def test_context_bonuses(self):
        """Test context bonuses."""
        text = "My favorite food is pizza"
        
        # Without context
        decision1 = self.gating.evaluate(text)
        
        # With consent context
        context = {"user_consent": True, "high_importance": True}
        decision2 = self.gating.evaluate(text, context=context)
        
        # Should have higher score with context
        assert decision2.score > decision1.score

    def test_threshold_adjustment(self):
        """Test threshold adjustment."""
        # Set very high thresholds
        self.gating.set_thresholds(allow=0.9, confirm=0.8, deny=0.1)
        
        # Text that would normally be allowed (but not explicit)
        text = "I like pizza"
        decision = self.gating.evaluate(text)
        
        # Should now require confirmation due to high threshold
        assert decision.decision == GateDecision.CONFIRM

    def test_confirmation_message_generation(self):
        """Test confirmation message generation."""
        text = "I think my favorite color might be blue"
        decision = self.gating.evaluate(text)
        
        assert decision.confirmation_message is not None
        assert "favorite color" in decision.confirmation_message.lower()
        assert "remember" in decision.confirmation_message.lower()

    def test_health_status(self):
        """Test health status reporting."""
        health = self.gating.health()
        assert health["status"] == "healthy"
        assert "thresholds" in health
        assert "patterns_loaded" in health


class TestPartAIntegration:
    """Integration tests for Part A components."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mic = MemoryIntentClassifier()
        self.wm = WorkingMemory()
        self.gating = WriteScoreGating()

    def test_memory_write_flow(self):
        """Test complete memory write flow."""
        session = "test_session"
        text = "Remember that my favorite color is red"
        
        # Step 1: Classify intent
        intent = self.mic.classify(text)
        assert intent.intent_present == True
        assert intent.intent_type == "write"
        assert intent.slot_key == "favorite_color"
        assert intent.slot_value == "red"
        
        # Step 2: Apply gating
        gate_decision = self.gating.evaluate(text, explicit=intent.explicit_write_flag)
        assert gate_decision.allowed == True
        
        # Step 3: Store in working memory
        if gate_decision.allowed:
            success = self.wm.put(
                session, 
                intent.slot_key, 
                intent.slot_value, 
                ttl=300.0,
                source="mic_classified"
            )
            assert success == True
            
            # Step 4: Verify storage
            slot = self.wm.get(session, intent.slot_key)
            assert slot is not None
            assert slot.value == intent.slot_value

    def test_memory_read_flow(self):
        """Test complete memory read flow."""
        session = "test_session"
        
        # Pre-populate working memory
        self.wm.put(session, "favorite_color", "blue", 300.0)
        
        # Query for information
        query = "What's my favorite color?"
        
        # Step 1: Classify intent
        intent = self.mic.classify(query)
        assert intent.intent_present == True
        assert intent.intent_type == "read"
        assert intent.slot_key == "favorite_color"
        
        # Step 2: Search working memory
        if intent.slot_key:
            slot = self.wm.get(session, intent.slot_key)
            assert slot is not None
            assert slot.value == "blue"
        else:
            # Fallback to search
            results = self.wm.search(session, query, k=1)
            assert len(results) > 0

    def test_confirmation_flow(self):
        """Test confirmation flow for mid-score cases."""
        session = "test_session"
        text = "I think my favorite color might be green"
        
        # Step 1: Classify intent
        intent = self.mic.classify(text)
        assert intent.intent_present == True
        assert intent.confirmation_required == True
        
        # Step 2: Apply gating
        gate_decision = self.gating.evaluate(text, explicit=intent.explicit_write_flag)
        assert gate_decision.decision == GateDecision.CONFIRM
        assert gate_decision.confirmation_message is not None
        
        # Step 3: Simulate user confirmation
        if gate_decision.decision == GateDecision.CONFIRM:
            # User confirms, proceed with storage
            success = self.wm.put(
                session,
                intent.slot_key or "uncertain_color",
                intent.slot_value or "green",
                ttl=300.0,
                source="user_confirmed"
            )
            assert success == True

    def test_error_handling(self):
        """Test error handling across components."""
        # Test with empty input
        intent = self.mic.classify("")
        assert intent.intent_present == False
        
        # Test with invalid TTL
        success = self.wm.put("session", "key", "value", -1.0)  # Negative TTL
        assert success == True  # Should handle gracefully
        
        # Test with None input
        decision = self.gating.evaluate(None)
        assert decision.allowed == False
        assert decision.decision == GateDecision.DENY

    def test_performance_metrics(self):
        """Test performance characteristics."""
        session = "perf_test"
        
        # Test multiple rapid operations
        start_time = time.time()
        for i in range(100):
            self.wm.put(session, f"key_{i}", f"value_{i}", 60.0)
        end_time = time.time()
        
        # Should complete quickly (less than 1 second for 100 operations)
        assert (end_time - start_time) < 1.0
        
        # Test search performance
        start_time = time.time()
        results = self.wm.search(session, "value", k=10)
        end_time = time.time()
        
        # Search should be fast (less than 0.1 seconds)
        assert (end_time - start_time) < 0.1


# Mock tests for WorkingMemoryManager (requires Redis)
class TestWorkingMemoryManager:
    """Test cases for WorkingMemoryManager (requires Redis)."""

    @pytest.mark.skipif(True, reason="Requires Redis server")
    def test_redis_integration(self):
        """Test Redis integration (requires Redis server)."""
        # This test would require a running Redis instance
        # For now, we'll skip it in the test suite
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
