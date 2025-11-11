"""
Part A Tests - Memory Intent Classifier & Write Score Gating (No Heavy Dependencies)

Tests the lightweight components that don't require sentence_transformers.
"""

import sys
import importlib.util
import pathlib
import pytest

# Direct imports to bypass __init__.py dependency chain
part_a_dir = pathlib.Path(__file__).parent.parent.parent / "ra9" / "memory" / "part_a"

spec_mic = importlib.util.spec_from_file_location(
    "memory_intent_classifier",
    part_a_dir / "memory_intent_classifier.py"
)
mic_module = importlib.util.module_from_spec(spec_mic)
spec_mic.loader.exec_module(mic_module)

spec_gating = importlib.util.spec_from_file_location(
    "write_score_gating",
    part_a_dir / "write_score_gating.py"
)
gating_module = importlib.util.module_from_spec(spec_gating)
spec_gating.loader.exec_module(gating_module)

MemoryIntentClassifier = mic_module.MemoryIntentClassifier
MemoryIntentResult = mic_module.MemoryIntentResult
IntentType = mic_module.IntentType

WriteScoreGating = gating_module.WriteScoreGating
WriteGateDecision = gating_module.WriteGateDecision
GateDecision = gating_module.GateDecision


@pytest.mark.part_a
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
    
    def test_classifier_idempotency(self):
        """Same input should produce same classification."""
        text = "Remember that I like pizza"
        result1 = self.classifier.classify(text)
        result2 = self.classifier.classify(text)
        
        assert result1.intent_type == result2.intent_type
        assert abs(result1.confidence - result2.confidence) < 0.01


@pytest.mark.part_a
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
        decision = self.gating.evaluate("Remember that I like pizza", explicit=True)
        assert decision.allowed
        assert decision.decision == GateDecision.ALLOW
        assert decision.score > self.gating.allow_threshold
    
    def test_ambiguous_write_confirmation(self):
        """Test that ambiguous writes require confirmation."""
        decision = self.gating.evaluate("I think I like pizza", explicit=False)
        # Should require confirmation or be denied
        assert decision.decision in [GateDecision.CONFIRM, GateDecision.DENY]
    
    def test_low_confidence_denied(self):
        """Test that low confidence writes are denied or require confirmation."""
        decision = self.gating.evaluate("Maybe I like pizza", explicit=False)
        assert not decision.allowed
        # Low confidence should be DENY or CONFIRM, not ALLOW
        assert decision.decision in [GateDecision.DENY, GateDecision.CONFIRM]
    
    def test_no_intent_denied(self):
        """Test that non-write intents are denied."""
        decision = self.gating.evaluate("What is the weather?", explicit=False)
        assert not decision.allowed
    
    def test_gating_monotonicity(self):
        """Explicit writes should have higher scores than implicit ones."""
        explicit_score = self.gating.evaluate("Remember that I like pizza", explicit=True).score
        implicit_score = self.gating.evaluate("I like pizza", explicit=False).score
        assert explicit_score >= implicit_score


@pytest.mark.part_a
class TestPartAIntegration:
    """Integration tests for Part A components."""
    
    def setup_method(self):
        self.classifier = MemoryIntentClassifier()
        self.gating = WriteScoreGating()
    
    def test_end_to_end_write_flow(self):
        """Test complete write flow: classify -> gate."""
        text = "Remember that my favorite color is blue"
        
        # Step 1: Classify intent
        intent = self.classifier.classify(text)
        assert intent.intent_present
        assert intent.intent_type == IntentType.WRITE.value
        
        # Step 2: Gate the write (using explicit flag from intent)
        decision = self.gating.evaluate(text, explicit=intent.explicit_write_flag)
        assert decision.allowed

