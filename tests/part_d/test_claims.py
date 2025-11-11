"""
Unit tests for claim extraction
"""

import pytest

from ra9.memory.part_d.models import AgentOutput
from ra9.memory.part_d.claim_extractor import ClaimExtractor


class TestClaimExtractor:
    """Test claim extraction functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.extractor = ClaimExtractor()
    
    def test_favorite_color_extraction(self):
        """Test extraction of favorite color claims"""
        text = "My fav color is Red."
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) > 0
        # Should extract color preference
        color_claims = [c for c in claims if "color" in c.canonical_form.lower()]
        assert len(color_claims) > 0
        
        # Check canonicalization
        canonical_form = color_claims[0].canonical_form.lower()
        assert "red" in canonical_form
    
    def test_birth_year_extraction(self):
        """Test extraction of birth year claims"""
        text = "I was born in 1990."
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) > 0
        # Should extract birth year
        year_claims = [c for c in claims if "1990" in c.canonical_form]
        assert len(year_claims) > 0
    
    def test_numeric_normalization(self):
        """Test numeric normalization"""
        text = "I have 30% confidence in this."
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) > 0
        # Should normalize percentage
        numeric_claims = [c for c in claims if "30" in c.canonical_form]
        assert len(numeric_claims) > 0
    
    def test_empty_text_handling(self):
        """Test handling of empty text"""
        text = ""
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) == 0
    
    def test_no_claims_found(self):
        """Test handling when no claims are found"""
        text = "Hello world"
        claims = self.extractor.extract_claims(text)
        
        # Should return empty list or minimal claims
        assert isinstance(claims, list)
    
    def test_multiple_claims_extraction(self):
        """Test extraction of multiple claims from one text"""
        text = "My favorite color is blue and I was born in 1985."
        claims = self.extractor.extract_claims(text)
        
        assert len(claims) >= 2
        # Should extract both color and birth year
        color_claims = [c for c in claims if "color" in c.canonical_form.lower()]
        year_claims = [c for c in claims if "1985" in c.canonical_form]
        
        assert len(color_claims) > 0
        assert len(year_claims) > 0
    
    def test_canonicalization_consistency(self):
        """Test that canonicalization is consistent"""
        text1 = "My FAVORITE color is RED."
        text2 = "my favorite color is red"
        
        claims1 = self.extractor.extract_claims(text1)
        claims2 = self.extractor.extract_claims(text2)
        
        # Should produce similar canonical forms
        canonical1 = [c.canonical_form.lower() for c in claims1]
        canonical2 = [c.canonical_form.lower() for c in claims2]
        
        # Check for overlap in canonical forms
        overlap = set(canonical1).intersection(set(canonical2))
        assert len(overlap) > 0
    
    def test_claim_structure(self):
        """Test that claims have proper structure"""
        text = "I like pizza."
        claims = self.extractor.extract_claims(text)
        
        if claims:
            claim = claims[0]
            assert hasattr(claim, 'subject')
            assert hasattr(claim, 'predicate')
            assert hasattr(claim, 'object')
            assert hasattr(claim, 'canonical_form')
            
            # All fields should be strings
            assert isinstance(claim.subject, str)
            assert isinstance(claim.predicate, str)
            assert isinstance(claim.object, str)
            assert isinstance(claim.canonical_form, str)
