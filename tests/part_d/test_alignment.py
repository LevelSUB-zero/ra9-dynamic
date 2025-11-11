"""
Unit tests for evidence alignment calculation
"""

import pytest

from ra9.memory.part_d.models import EvidenceObject, Claim
from ra9.memory.part_d.evidence_alignment import EvidenceAlignmentCalculator


class TestEvidenceAlignment:
    """Test evidence alignment calculation"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.calculator = EvidenceAlignmentCalculator()
    
    def test_exact_match_alignment(self):
        """Test that exact matches produce high alignment scores"""
        claims = [
            Claim(subject="age", predicate="is", object="30", canonical_form="age 30", confidence=0.8)
        ]
        
        evidence = [
            EvidenceObject(
                evidence_id="ev1",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="The person's age is 30",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should produce high alignment (> 0.8)
        assert alignment > 0.8
    
    def test_contradiction_alignment(self):
        """Test that contradictions produce negative alignment scores"""
        claims = [
            Claim(subject="age", predicate="is", object="30", canonical_form="age 30", confidence=0.8)
        ]
        
        evidence = [
            EvidenceObject(
                evidence_id="ev2",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="The person's age is not 30, it is 25",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should produce negative alignment (< -0.5)
        assert alignment < -0.5
    
    def test_no_evidence_alignment(self):
        """Test that no evidence produces neutral alignment"""
        claims = [
            Claim(subject="age", predicate="is", object="30", canonical_form="age 30", confidence=0.8)
        ]
        
        evidence = []
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should produce neutral alignment (≈ 0)
        assert abs(alignment) < 0.1
    
    def test_embedding_similarity_fallback(self):
        """Test embedding similarity fallback"""
        claims = [
            Claim(subject="color", predicate="is", object="blue", canonical_form="color blue", confidence=0.8)
        ]
        
        evidence = [
            EvidenceObject(
                evidence_id="ev3",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.8,
                content="The preferred color is azure",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should produce positive alignment due to semantic similarity
        assert alignment > 0.0
    
    def test_multiple_claims_alignment(self):
        """Test alignment with multiple claims"""
        claims = [
            Claim(subject="age", predicate="is", object="30", canonical_form="age 30", confidence=0.8),
            Claim(subject="color", predicate="is", object="blue", canonical_form="color blue", confidence=0.8)
        ]
        
        evidence = [
            EvidenceObject(
                evidence_id="ev4",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="The person is 30 years old and likes blue color",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should produce high alignment due to multiple matches
        assert alignment > 0.7
    
    def test_mixed_evidence_alignment(self):
        """Test alignment with mixed supporting and contradicting evidence"""
        claims = [
            Claim(subject="age", predicate="is", object="30", canonical_form="age 30", confidence=0.8)
        ]
        
        evidence = [
            EvidenceObject(
                evidence_id="ev5",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="The person's age is 30",
                content_type="text",
                timestamp=1234567890
            ),
            EvidenceObject(
                evidence_id="ev6",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.7,
                content="The person's age is not 30",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should produce high alignment (exact match found)
        assert alignment > 0.8
    
    def test_tanh_scaling(self):
        """Test that tanh scaling is applied correctly"""
        claims = [
            Claim(subject="test", predicate="is", object="value", canonical_form="test value", confidence=0.8)
        ]
        
        evidence = [
            EvidenceObject(
                evidence_id="ev7",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=1.0,
                content="test value",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should be in range (-1, 1) due to tanh scaling
        assert -1.0 < alignment < 1.0
    
    def test_empty_claims_handling(self):
        """Test handling of empty claims list"""
        claims = []
        evidence = [
            EvidenceObject(
                evidence_id="ev8",
                signer_id="test_signer",
                signature="valid_signature",
                confidence=0.9,
                content="Some evidence",
                content_type="text",
                timestamp=1234567890
            )
        ]
        
        alignment = self.calculator.calculate_alignment(claims, evidence)
        
        # Should return 0 for empty claims
        assert alignment == 0.0
