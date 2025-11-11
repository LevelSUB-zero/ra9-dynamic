"""
Memory Consent Validator

Validates user consent for memory operations and data processing.
"""

from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum


class ConsentType(Enum):
    """Types of consent"""
    MEMORY_READ = "memory_read"
    MEMORY_WRITE = "memory_write"
    MEMORY_UPDATE = "memory_update"
    MEMORY_DELETE = "memory_delete"
    DATA_PROCESSING = "data_processing"
    ANALYTICS = "analytics"
    DEBUGGING = "debugging"


@dataclass
class ConsentRecord:
    """Record of user consent"""
    user_id: str
    consent_type: ConsentType
    granted: bool
    timestamp: datetime
    expires_at: Optional[datetime] = None
    scope: Optional[str] = None  # Specific scope or "all"
    metadata: Optional[Dict[str, Any]] = None


class ConsentValidator:
    """Validates user consent for operations"""
    
    def __init__(self):
        self.consent_records: Dict[str, List[ConsentRecord]] = {}
        self.default_consent_duration = timedelta(days=30)
    
    def grant_consent(
        self,
        user_id: str,
        consent_type: ConsentType,
        scope: Optional[str] = None,
        duration: Optional[timedelta] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ConsentRecord:
        """
        Grant consent for a specific operation type
        
        Args:
            user_id: User identifier
            consent_type: Type of consent
            scope: Specific scope (optional)
            duration: Consent duration (default: 30 days)
            metadata: Additional metadata
            
        Returns:
            ConsentRecord: Created consent record
        """
        expires_at = datetime.utcnow() + (duration or self.default_consent_duration)
        
        consent = ConsentRecord(
            user_id=user_id,
            consent_type=consent_type,
            granted=True,
            timestamp=datetime.utcnow(),
            expires_at=expires_at,
            scope=scope,
            metadata=metadata
        )
        
        if user_id not in self.consent_records:
            self.consent_records[user_id] = []
        
        self.consent_records[user_id].append(consent)
        return consent
    
    def revoke_consent(
        self,
        user_id: str,
        consent_type: ConsentType,
        scope: Optional[str] = None
    ) -> bool:
        """
        Revoke consent for a specific operation type
        
        Args:
            user_id: User identifier
            consent_type: Type of consent
            scope: Specific scope (optional)
            
        Returns:
            bool: True if consent was revoked
        """
        if user_id not in self.consent_records:
            return False
        
        # Find and revoke matching consent
        for consent in self.consent_records[user_id]:
            if (consent.consent_type == consent_type and 
                consent.granted and 
                (scope is None or consent.scope == scope or consent.scope == "all")):
                consent.granted = False
                consent.timestamp = datetime.utcnow()
                return True
        
        return False
    
    def check_consent(
        self,
        user_id: str,
        consent_type: ConsentType,
        scope: Optional[str] = None
    ) -> bool:
        """
        Check if user has valid consent for an operation
        
        Args:
            user_id: User identifier
            consent_type: Type of consent
            scope: Specific scope (optional)
            
        Returns:
            bool: True if consent is valid
        """
        if user_id not in self.consent_records:
            return False
        
        now = datetime.utcnow()
        
        # Check for valid consent
        for consent in self.consent_records[user_id]:
            if (consent.consent_type == consent_type and 
                consent.granted and 
                (consent.expires_at is None or consent.expires_at > now) and
                (scope is None or consent.scope == scope or consent.scope == "all")):
                return True
        
        return False
    
    def get_user_consents(self, user_id: str) -> List[ConsentRecord]:
        """Get all consent records for a user"""
        return self.consent_records.get(user_id, [])
    
    def get_active_consents(self, user_id: str) -> List[ConsentRecord]:
        """Get active (non-expired) consent records for a user"""
        if user_id not in self.consent_records:
            return []
        
        now = datetime.utcnow()
        active_consents = []
        
        for consent in self.consent_records[user_id]:
            if (consent.granted and 
                (consent.expires_at is None or consent.expires_at > now)):
                active_consents.append(consent)
        
        return active_consents
    
    def validate_memory_operation(
        self,
        user_id: str,
        operation: str,
        memory_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validate consent for memory operations
        
        Args:
            user_id: User identifier
            operation: Memory operation (read, write, update, delete)
            memory_id: Specific memory ID (optional)
            
        Returns:
            Dict with validation result
        """
        consent_type_map = {
            "read": ConsentType.MEMORY_READ,
            "write": ConsentType.MEMORY_WRITE,
            "update": ConsentType.MEMORY_UPDATE,
            "delete": ConsentType.MEMORY_DELETE
        }
        
        consent_type = consent_type_map.get(operation)
        if not consent_type:
            return {
                "valid": False,
                "error": f"Unknown operation: {operation}",
                "consent_required": True
            }
        
        has_consent = self.check_consent(user_id, consent_type, memory_id)
        
        return {
            "valid": has_consent,
            "consent_required": not has_consent,
            "consent_type": consent_type.value,
            "user_id": user_id,
            "operation": operation,
            "memory_id": memory_id
        }
    
    def cleanup_expired_consents(self):
        """Remove expired consent records"""
        now = datetime.utcnow()
        
        for user_id in list(self.consent_records.keys()):
            self.consent_records[user_id] = [
                consent for consent in self.consent_records[user_id]
                if consent.expires_at is None or consent.expires_at > now
            ]
            
            # Remove user if no consents remain
            if not self.consent_records[user_id]:
                del self.consent_records[user_id]
    
    def get_consent_summary(self) -> Dict[str, Any]:
        """Get summary of consent records"""
        total_users = len(self.consent_records)
        total_consents = sum(len(consents) for consents in self.consent_records.values())
        
        # Count by type
        type_counts = {}
        for consents in self.consent_records.values():
            for consent in consents:
                consent_type = consent.consent_type.value
                type_counts[consent_type] = type_counts.get(consent_type, 0) + 1
        
        return {
            "total_users": total_users,
            "total_consents": total_consents,
            "consent_types": type_counts,
            "active_consents": sum(
                len(self.get_active_consents(user_id)) 
                for user_id in self.consent_records.keys()
            )
        }
