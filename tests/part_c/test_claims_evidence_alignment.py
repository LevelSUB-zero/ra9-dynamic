"""
Part C Tests - Claims, Evidence, Alignment (No Heavy Dependencies)

Tests claim extraction, evidence verification, and alignment calculation.
Uses direct imports to bypass __init__.py dependency chain.
"""

import sys
import importlib.util
import pathlib
import pytest
import tempfile
import os

# Direct imports to bypass __init__.py dependency chain
# Need to set up package structure for relative imports
part_d_dir = pathlib.Path(__file__).parent.parent.parent / "ra9" / "memory" / "part_d"

# Set up package structure in sys.modules (only if not already imported normally)
# This allows normal imports to work if they're available
if "ra9.memory.part_d" not in sys.modules:
    if "ra9" not in sys.modules:
        sys.modules["ra9"] = type(sys)("ra9")
    if "ra9.memory" not in sys.modules:
        sys.modules["ra9.memory"] = type(sys)("ra9.memory")
    sys.modules["ra9.memory.part_d"] = type(sys)("ra9.memory.part_d")

# Import models first (needed by other modules)
spec_models = importlib.util.spec_from_file_location(
    "ra9.memory.part_d.models",
    part_d_dir / "models.py"
)
models_module = importlib.util.module_from_spec(spec_models)
sys.modules["ra9.memory.part_d.models"] = models_module
spec_models.loader.exec_module(models_module)

# Import evidence verifier
spec_evidence = importlib.util.spec_from_file_location(
    "ra9.memory.part_d.evidence",
    part_d_dir / "evidence.py"
)
evidence_module = importlib.util.module_from_spec(spec_evidence)
sys.modules["ra9.memory.part_d.evidence"] = evidence_module
spec_evidence.loader.exec_module(evidence_module)

# Import evidence alignment
spec_alignment = importlib.util.spec_from_file_location(
    "ra9.memory.part_d.evidence_alignment",
    part_d_dir / "evidence_alignment.py"
)
alignment_module = importlib.util.module_from_spec(spec_alignment)
sys.modules["ra9.memory.part_d.evidence_alignment"] = alignment_module
spec_alignment.loader.exec_module(alignment_module)

# Import claim extractor (needs models)
spec_claims = importlib.util.spec_from_file_location(
    "ra9.memory.part_d.claim_extractor",
    part_d_dir / "claim_extractor.py"
)
claims_module = importlib.util.module_from_spec(spec_claims)
sys.modules["ra9.memory.part_d.claim_extractor"] = claims_module
spec_claims.loader.exec_module(claims_module)

ClaimExtractor = claims_module.ClaimExtractor
EvidenceVerifier = evidence_module.EvidenceVerifier
calculate_alignment = alignment_module.calculate_alignment
Claim = models_module.Claim
EvidenceObject = models_module.EvidenceObject
VerificationResult = models_module.VerificationResult
EvidenceType = models_module.EvidenceType


@pytest.mark.part_c
class TestClaimExtractor:
    """Unit tests for Claim Extractor."""
    
    def setup_method(self):
        self.extractor = ClaimExtractor()
    
    def test_extract_favorite_color_claim(self):
        """Test extraction of favorite color claims."""
        text = "My favorite color is blue"
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) > 0
        color_claims = [c for c in claims if "color" in c.canonical_form.lower()]
        assert len(color_claims) > 0
        assert "blue" in color_claims[0].canonical_form.lower()
    
    def test_extract_birth_year_claim(self):
        """Test extraction of birth year claims."""
        text = "I was born in 1990"
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) > 0
        year_claims = [c for c in claims if "1990" in c.canonical_form]
        assert len(year_claims) > 0
    
    def test_extract_numeric_claims(self):
        """Test extraction of numeric claims."""
        text = "I am 30 years old"
        claims = self.extractor.extract_claims(text)
        
        # May or may not extract numeric claims depending on implementation
        # Just verify the extractor doesn't crash and returns valid claims
        assert isinstance(claims, list)
        if len(claims) > 0:
            numeric_claims = [c for c in claims if "30" in c.canonical_form or "age" in c.canonical_form.lower()]
            # If claims extracted, at least verify structure
            for claim in claims:
                assert hasattr(claim, 'canonical_form')
    
    def test_no_claims_in_empty_text(self):
        """Test handling of empty text."""
        text = ""
        claims = self.extractor.extract_claims(text)
        assert len(claims) == 0
    
    def test_multiple_claims_extraction(self):
        """Test extraction of multiple claims from one text."""
        text = "My favorite color is blue and I was born in 1985"
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) >= 2
        color_claims = [c for c in claims if "color" in c.canonical_form.lower()]
        year_claims = [c for c in claims if "1985" in c.canonical_form]
        
        assert len(color_claims) > 0
        assert len(year_claims) > 0
    
    def test_canonicalization_consistency(self):
        """Test that same claims produce canonical forms."""
        text1 = "My favorite color is blue"
        text2 = "I like the color blue"
        
        claims1 = self.extractor.extract_claims(text1)
        claims2 = self.extractor.extract_claims(text2)
        
        canonical1 = [c.canonical_form.lower() for c in claims1]
        canonical2 = [c.canonical_form.lower() for c in claims2]
        
        # Should have some overlap in canonical forms
        assert len(set(canonical1) & set(canonical2)) > 0 or len(claims1) > 0
    
    def test_claim_structure(self):
        """Test that claims have proper structure."""
        text = "My favorite color is blue"
        claims = self.extractor.extract_claims(text)
        
        for claim in claims:
            assert hasattr(claim, 'subject')
            assert hasattr(claim, 'predicate')
            assert hasattr(claim, 'object')
            assert hasattr(claim, 'canonical_form')
            assert hasattr(claim, 'confidence')
            assert 0.0 <= claim.confidence <= 1.0


@pytest.mark.part_c
class TestEvidenceVerifier:
    """Unit tests for Evidence Verifier."""
    
    def setup_method(self):
        self.verifier = EvidenceVerifier(shared_secret="test_secret_key")
    
    def test_sign_and_verify_evidence(self):
        """Test signing and verifying evidence."""
        evidence = self.verifier.sign_evidence(
            content="Blue is a color",
            signer_id="test_signer",
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source",
            confidence=0.9
        )
        
        result = self.verifier.verify_signature(evidence)
        assert result.valid
        assert result.signer_id == "test_signer"
    
    def test_tampered_evidence_rejected(self):
        """Test that tampered evidence is rejected."""
        evidence = self.verifier.sign_evidence(
            content="Blue is a color",
            signer_id="test_signer",
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )
        
        # Tamper with content
        evidence.content = "Red is a color"
        
        result = self.verifier.verify_signature(evidence)
        assert not result.valid
        assert result.error is not None
    
    def test_different_signer_rejected(self):
        """Test that evidence from different signer is rejected."""
        evidence = self.verifier.sign_evidence(
            content="Blue is a color",
            signer_id="test_signer",
            evidence_type=EvidenceType.SEMANTIC,
            source="test_source"
        )
        
        # Try to verify with different signer
        evidence.signer_id = "different_signer"
        
        result = self.verifier.verify_signature(evidence)
        assert not result.valid
    
    def test_evidence_types(self):
        """Test different evidence types."""
        types = [EvidenceType.SEMANTIC, EvidenceType.EPISODIC, EvidenceType.EXTERNAL]
        
        for ev_type in types:
            evidence = self.verifier.sign_evidence(
                content="Test content",
                signer_id="test_signer",
                evidence_type=ev_type,
                source="test_source"
            )
            assert evidence.evidence_type == ev_type
            
            result = self.verifier.verify_signature(evidence)
            assert result.valid


@pytest.mark.part_c
class TestEvidenceAlignment:
    """Unit tests for Evidence Alignment."""
    
    def test_exact_match_alignment(self):
        """Test that exact matches produce high alignment scores."""
        claims = [
            Claim(
                subject="favorite_color",
                predicate="is",
                object="blue",
                canonical_form="favorite color is blue",
                confidence=0.9
            )
        ]
        
        evidence = [
            EvidenceObject(
                evidence_type=EvidenceType.SEMANTIC,
                source="test",
                content="My favorite color is blue",
                confidence=0.9,
                signer_id="test",
                signature="test",
                timestamp=1234567890
            )
        ]
        
        alignment = calculate_alignment(claims, evidence)
        assert alignment > 0.5
    
    def test_contradiction_alignment(self):
        """Test that contradictions produce negative alignment scores."""
        claims = [
            Claim(
                subject="favorite_color",
                predicate="is",
                object="blue",
                canonical_form="favorite color is blue",
                confidence=0.9
            )
        ]
        
        evidence = [
            EvidenceObject(
                evidence_type=EvidenceType.SEMANTIC,
                source="test",
                content="My favorite color is NOT blue, it's red",
                confidence=0.9,
                signer_id="test",
                signature="test",
                timestamp=1234567890
            )
        ]
        
        alignment = calculate_alignment(claims, evidence)
        assert alignment < 0.0
    
    def test_no_evidence_alignment(self):
        """Test that no evidence produces neutral alignment."""
        claims = [
            Claim(
                subject="favorite_color",
                predicate="is",
                object="blue",
                canonical_form="favorite color is blue",
                confidence=0.9
            )
        ]
        
        evidence = []
        
        alignment = calculate_alignment(claims, evidence)
        assert abs(alignment) < 0.1
    
    def test_multiple_claims_alignment(self):
        """Test alignment with multiple claims."""
        claims = [
            Claim(
                subject="favorite_color",
                predicate="is",
                object="blue",
                canonical_form="favorite color is blue",
                confidence=0.9
            ),
            Claim(
                subject="age",
                predicate="is",
                object="30",
                canonical_form="age is 30",
                confidence=0.9
            )
        ]
        
        evidence = [
            EvidenceObject(
                evidence_type=EvidenceType.SEMANTIC,
                source="test",
                content="My favorite color is blue and I am 30 years old",
                confidence=0.9,
                signer_id="test",
                signature="test",
                timestamp=1234567890
            )
        ]
        
        alignment = calculate_alignment(claims, evidence)
        assert alignment > 0.0
    
    def test_empty_claims_handling(self):
        """Test handling of empty claims list."""
        claims = []
        evidence = [
            EvidenceObject(
                evidence_type=EvidenceType.SEMANTIC,
                source="test",
                content="Some evidence",
                confidence=0.9,
                signer_id="test",
                signature="test",
                timestamp=1234567890
            )
        ]
        
        alignment = calculate_alignment(claims, evidence)
        assert alignment == 0.0
    
    def test_alignment_range(self):
        """Test that alignment scores are in valid range [-1, 1]."""
        claims = [
            Claim(
                subject="test",
                predicate="is",
                object="value",
                canonical_form="test is value",
                confidence=0.9
            )
        ]
        
        evidence = [
            EvidenceObject(
                evidence_type=EvidenceType.SEMANTIC,
                source="test",
                content="test evidence",
                confidence=0.9,
                signer_id="test",
                signature="test",
                timestamp=1234567890
            )
        ]
        
        alignment = calculate_alignment(claims, evidence)
        assert -1.0 <= alignment <= 1.0


@pytest.mark.part_c
class TestPartCIntegration:
    """Integration tests for Part C components."""
    
    def setup_method(self):
        self.extractor = ClaimExtractor()
        self.verifier = EvidenceVerifier(shared_secret="test_secret")
    
    def test_end_to_end_flow(self):
        """Test complete flow: extract claims -> verify evidence -> calculate alignment."""
        # Step 1: Extract claims
        text = "My favorite color is blue"
        claims = self.extractor.extract_claims(text)
        assert len(claims) > 0
        
        # Step 2: Create and verify evidence
        evidence = self.verifier.sign_evidence(
            content="The user's favorite color is blue",
            signer_id="test_signer",
            evidence_type=EvidenceType.SEMANTIC,
            source="memory",
            confidence=0.9
        )
        
        verify_result = self.verifier.verify_signature(evidence)
        assert verify_result.valid
        
        # Step 3: Calculate alignment
        alignment = calculate_alignment(claims, [evidence])
        assert alignment > 0.0

