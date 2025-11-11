"""
PII Redaction Service

Redacts personally identifiable information from text content
before processing and storage.
"""

import re
from typing import Dict, List, Set, Optional
from dataclasses import dataclass


@dataclass
class PIIPattern:
    """PII pattern definition"""
    name: str
    pattern: str
    replacement: str
    sensitivity: str  # "high", "medium", "low"


class PIIRedactor:
    """Redacts PII from text content"""
    
    def __init__(self):
        self.patterns = self._load_pii_patterns()
        self.redacted_items: Dict[str, List[str]] = {}
    
    def _load_pii_patterns(self) -> List[PIIPattern]:
        """Load PII detection patterns"""
        return [
            # Email addresses
            PIIPattern(
                name="email",
                pattern=r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                replacement="[EMAIL_REDACTED]",
                sensitivity="high"
            ),
            
            # Phone numbers (US format)
            PIIPattern(
                name="phone_us",
                pattern=r'\b(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})\b',
                replacement="[PHONE_REDACTED]",
                sensitivity="high"
            ),
            
            # SSN (US format)
            PIIPattern(
                name="ssn",
                pattern=r'\b(?!000|666|9\d{2})\d{3}[-.\s]?(?!00)\d{2}[-.\s]?(?!0000)\d{4}\b',
                replacement="[SSN_REDACTED]",
                sensitivity="high"
            ),
            
            # Credit card numbers
            PIIPattern(
                name="credit_card",
                pattern=r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
                replacement="[CARD_REDACTED]",
                sensitivity="high"
            ),
            
            # IP addresses
            PIIPattern(
                name="ip_address",
                pattern=r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b',
                replacement="[IP_REDACTED]",
                sensitivity="medium"
            ),
            
            # Names (basic pattern - would need more sophisticated NLP in production)
            PIIPattern(
                name="name_basic",
                pattern=r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',
                replacement="[NAME_REDACTED]",
                sensitivity="medium"
            ),
            
            # Addresses (basic pattern)
            PIIPattern(
                name="address",
                pattern=r'\b\d+\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd)\b',
                replacement="[ADDRESS_REDACTED]",
                sensitivity="high"
            ),
        ]
    
    def redact_text(self, text: str, sensitivity_level: str = "medium") -> Dict[str, any]:
        """
        Redact PII from text content
        
        Args:
            text: Input text to redact
            sensitivity_level: Minimum sensitivity level to redact ("low", "medium", "high")
            
        Returns:
            Dict containing redacted text and metadata
        """
        if not text:
            return {"redacted_text": "", "redacted_items": [], "redaction_count": 0}
        
        redacted_text = text
        redacted_items = []
        redaction_count = 0
        
        # Filter patterns by sensitivity level
        sensitivity_order = {"low": 0, "medium": 1, "high": 2}
        min_sensitivity = sensitivity_order.get(sensitivity_level, 1)
        
        applicable_patterns = [
            p for p in self.patterns 
            if sensitivity_order.get(p.sensitivity, 0) >= min_sensitivity
        ]
        
        for pattern in applicable_patterns:
            matches = re.findall(pattern.pattern, redacted_text, re.IGNORECASE)
            if matches:
                redacted_text = re.sub(
                    pattern.pattern, 
                    pattern.replacement, 
                    redacted_text, 
                    flags=re.IGNORECASE
                )
                redacted_items.extend([{
                    "type": pattern.name,
                    "sensitivity": pattern.sensitivity,
                    "count": len(matches)
                }])
                redaction_count += len(matches)
        
        # Store redacted items for audit
        self.redacted_items[hash(text)] = redacted_items
        
        return {
            "redacted_text": redacted_text,
            "redacted_items": redacted_items,
            "redaction_count": redaction_count,
            "original_length": len(text),
            "redacted_length": len(redacted_text)
        }
    
    def redact_event_payload(self, payload: Dict[str, any]) -> Dict[str, any]:
        """
        Redact PII from event payload
        
        Args:
            payload: Event payload dictionary
            
        Returns:
            Redacted payload
        """
        redacted_payload = payload.copy()
        
        # Fields that commonly contain PII
        pii_fields = ["text", "content", "message", "query", "response", "user_id"]
        
        for field in pii_fields:
            if field in redacted_payload and isinstance(redacted_payload[field], str):
                result = self.redact_text(redacted_payload[field])
                redacted_payload[field] = result["redacted_text"]
                
                # Add redaction metadata
                if result["redaction_count"] > 0:
                    redacted_payload[f"{field}_redaction_metadata"] = {
                        "redacted_items": result["redacted_items"],
                        "redaction_count": result["redaction_count"]
                    }
        
        return redacted_payload
    
    def get_redaction_summary(self) -> Dict[str, any]:
        """Get summary of redaction activity"""
        total_redactions = sum(
            len(items) for items in self.redacted_items.values()
        )
        
        return {
            "total_redacted_texts": len(self.redacted_items),
            "total_redactions": total_redactions,
            "redaction_types": self._get_redaction_type_counts()
        }
    
    def _get_redaction_type_counts(self) -> Dict[str, int]:
        """Get counts by redaction type"""
        type_counts = {}
        for items in self.redacted_items.values():
            for item in items:
                item_type = item["type"]
                type_counts[item_type] = type_counts.get(item_type, 0) + item["count"]
        return type_counts
    
    def clear_redaction_history(self):
        """Clear redaction history (for privacy)"""
        self.redacted_items.clear()
    
    def detect_pii(self, text: str) -> bool:
        """
        Detect if text contains PII (without redacting)
        
        Args:
            text: Input text to check
            
        Returns:
            True if PII detected, False otherwise
        """
        if not text:
            return False
        
        # Check if any pattern matches
        for pattern in self.patterns:
            if re.search(pattern.pattern, text, re.IGNORECASE):
                return True
        
        return False