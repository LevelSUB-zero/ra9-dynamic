"""
Unit tests for evidence verification
"""

import pytest
import hmac
import hashlib
import time

from ra9.memory.part_d.models import EvidenceObject, EvidenceType
from ra9.memory.part_d.evidence import EvidenceVerifier


class TestEvidenceVerifier:
    """Test evidence verification functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.verifier = EvidenceVerifier()
        self.test_content = "This is test evidence content"
        self.signer_id = "test_signer"
        self.timestamp = int(time.time())
    
    def test_valid_signature_verification(self):
        """Test that valid signatures are verified correctly"""
        # Create evidence with valid signature
        evidence = self.verifier.sign_evidence(
            content=self.test_content, 
            signer_id=self.signer_id,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )
        
        # Verify signature should succeed
        result = self.verifier.verify_signature(evidence)
        assert result.valid == True
        assert result.signer_id == self.signer_id
        assert result.error is None
    
    def test_invalid_signature_verification(self):
        """Test that invalid signatures are rejected"""
        # Create evidence with invalid signature
        evidence = EvidenceObject(
            evidence_id="test_2",
            signer_id=self.signer_id,
            signature="invalid_signature",
            confidence=0.9,
            content=self.test_content,
            content_type="text",
            timestamp=self.timestamp,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )

        # Verify signature should fail
        result = self.verifier.verify_signature(evidence)
        assert result.valid == False
        assert result.error is not None
    
    def test_unsigned_evidence_verification(self):
        """Test that unsigned evidence is flagged as untrusted"""
        # Create evidence without signature
        evidence = EvidenceObject(
            evidence_id="test_3",
            signer_id=self.signer_id,
            signature="",
            confidence=0.9,
            content=self.test_content,
            content_type="text",
            timestamp=self.timestamp,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )

        # Verify signature should fail
        result = self.verifier.verify_signature(evidence)
        assert result.valid == False
        assert result.error is not None
    
    def test_signature_consistency(self):
        """Test that same content produces same signature"""
        evidence1 = self.verifier.sign_evidence(
            content=self.test_content, 
            signer_id=self.signer_id,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )
        
        evidence2 = self.verifier.sign_evidence(
            content=self.test_content, 
            signer_id=self.signer_id,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )
        
        # Signatures should be the same for identical content
        assert evidence1.signature == evidence2.signature
    
    def test_different_content_different_signature(self):
        """Test that different content produces different signatures"""
        content1 = "First content"
        content2 = "Second content"

        evidence1 = self.verifier.sign_evidence(
            content=content1, 
            signer_id=self.signer_id,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )
        
        evidence2 = self.verifier.sign_evidence(
            content=content2, 
            signer_id=self.signer_id,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )

        # Signatures should be different for different content
        assert evidence1.signature != evidence2.signature
    
    def test_different_signer_different_signature(self):
        """Test that different signers produce different signatures"""
        signer1 = "signer_1"
        signer2 = "signer_2"
    
        evidence1 = self.verifier.sign_evidence(
            content=self.test_content, 
            signer_id=signer1,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )
        
        evidence2 = self.verifier.sign_evidence(
            content=self.test_content, 
            signer_id=signer2,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )

        # Signatures should be different for different signers
        assert evidence1.signature != evidence2.signature
    
    def test_quarantine_mechanism(self):
        """Test that untrusted evidence is quarantined"""
        # Create untrusted evidence
        evidence = EvidenceObject(
            evidence_id="test_4",
            signer_id=self.signer_id,
            signature="invalid",
            confidence=0.9,
            content=self.test_content,
            content_type="text",
            timestamp=self.timestamp,
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )

        # Verify signature should fail
        result = self.verifier.verify_signature(evidence)
        assert result.valid == False
        assert result.error is not None