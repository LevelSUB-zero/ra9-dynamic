"""
Tool Permit Manager

Manages permits for tool execution with human approval workflows.
"""

from typing import Dict, Any, Optional, List, Set
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum


class ToolRiskLevel(Enum):
    """Tool risk levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PermitStatus(Enum):
    """Permit status"""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"


@dataclass
class ToolPermit:
    """Tool execution permit"""
    permit_id: str
    user_id: str
    tool_name: str
    tool_parameters: Dict[str, Any]
    risk_level: ToolRiskLevel
    status: PermitStatus
    requested_at: datetime
    approved_at: Optional[datetime] = None
    approved_by: Optional[str] = None
    expires_at: Optional[datetime] = None
    justification: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class ToolPermitManager:
    """Manages tool execution permits"""
    
    def __init__(self):
        self.permits: Dict[str, ToolPermit] = {}
        self.tool_risk_levels: Dict[str, ToolRiskLevel] = self._load_tool_risk_levels()
        self.auto_approve_low_risk = True
        self.default_permit_duration = timedelta(hours=1)
    
    def _load_tool_risk_levels(self) -> Dict[str, ToolRiskLevel]:
        """Load risk levels for known tools"""
        return {
            # Low risk tools
            "file_read": ToolRiskLevel.LOW,
            "web_search": ToolRiskLevel.LOW,
            "calculator": ToolRiskLevel.LOW,
            "text_analysis": ToolRiskLevel.LOW,
            
            # Medium risk tools
            "file_write": ToolRiskLevel.MEDIUM,
            "database_query": ToolRiskLevel.MEDIUM,
            "api_call": ToolRiskLevel.MEDIUM,
            "email_send": ToolRiskLevel.MEDIUM,
            
            # High risk tools
            "file_delete": ToolRiskLevel.HIGH,
            "system_command": ToolRiskLevel.HIGH,
            "network_scan": ToolRiskLevel.HIGH,
            "user_management": ToolRiskLevel.HIGH,
            
            # Critical risk tools
            "system_shutdown": ToolRiskLevel.CRITICAL,
            "database_drop": ToolRiskLevel.CRITICAL,
            "security_override": ToolRiskLevel.CRITICAL,
            "admin_privileges": ToolRiskLevel.CRITICAL,
        }
    
    def request_permit(
        self,
        user_id: str,
        tool_name: str,
        tool_parameters: Dict[str, Any],
        justification: Optional[str] = None,
        duration: Optional[timedelta] = None
    ) -> ToolPermit:
        """
        Request a permit for tool execution
        
        Args:
            user_id: User requesting the permit
            tool_name: Name of the tool
            tool_parameters: Tool parameters
            justification: Justification for tool use
            duration: Permit duration (default: 1 hour)
            
        Returns:
            ToolPermit: Created permit
        """
        import uuid
        
        permit_id = str(uuid.uuid4())
        risk_level = self.tool_risk_levels.get(tool_name, ToolRiskLevel.MEDIUM)
        
        permit = ToolPermit(
            permit_id=permit_id,
            user_id=user_id,
            tool_name=tool_name,
            tool_parameters=tool_parameters,
            risk_level=risk_level,
            status=PermitStatus.PENDING,
            requested_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + (duration or self.default_permit_duration),
            justification=justification
        )
        
        self.permits[permit_id] = permit
        
        # Auto-approve low risk tools if enabled
        if (self.auto_approve_low_risk and 
            risk_level == ToolRiskLevel.LOW and 
            self._is_safe_tool_usage(tool_name, tool_parameters)):
            self.approve_permit(permit_id, "system", "Auto-approved low risk tool")
        
        return permit
    
    def approve_permit(
        self,
        permit_id: str,
        approved_by: str,
        approval_notes: Optional[str] = None
    ) -> bool:
        """
        Approve a tool permit
        
        Args:
            permit_id: Permit ID
            approved_by: Who approved the permit
            approval_notes: Additional approval notes
            
        Returns:
            bool: True if approved successfully
        """
        if permit_id not in self.permits:
            return False
        
        permit = self.permits[permit_id]
        if permit.status != PermitStatus.PENDING:
            return False
        
        permit.status = PermitStatus.APPROVED
        permit.approved_at = datetime.utcnow()
        permit.approved_by = approved_by
        
        if approval_notes:
            permit.metadata = permit.metadata or {}
            permit.metadata["approval_notes"] = approval_notes
        
        return True
    
    def deny_permit(
        self,
        permit_id: str,
        denied_by: str,
        denial_reason: Optional[str] = None
    ) -> bool:
        """
        Deny a tool permit
        
        Args:
            permit_id: Permit ID
            denied_by: Who denied the permit
            denial_reason: Reason for denial
            
        Returns:
            bool: True if denied successfully
        """
        if permit_id not in self.permits:
            return False
        
        permit = self.permits[permit_id]
        if permit.status != PermitStatus.PENDING:
            return False
        
        permit.status = PermitStatus.DENIED
        permit.approved_by = denied_by
        
        if denial_reason:
            permit.metadata = permit.metadata or {}
            permit.metadata["denial_reason"] = denial_reason
        
        return True
    
    def check_permit(self, permit_id: str) -> bool:
        """
        Check if a permit is valid for execution
        
        Args:
            permit_id: Permit ID
            
        Returns:
            bool: True if permit is valid
        """
        if permit_id not in self.permits:
            return False
        
        permit = self.permits[permit_id]
        now = datetime.utcnow()
        
        # Check if permit is approved and not expired
        if (permit.status == PermitStatus.APPROVED and 
            (permit.expires_at is None or permit.expires_at > now)):
            return True
        
        return False
    
    def get_pending_permits(self) -> List[ToolPermit]:
        """Get all pending permits"""
        return [
            permit for permit in self.permits.values()
            if permit.status == PermitStatus.PENDING
        ]
    
    def get_user_permits(self, user_id: str) -> List[ToolPermit]:
        """Get all permits for a user"""
        return [
            permit for permit in self.permits.values()
            if permit.user_id == user_id
        ]
    
    def cleanup_expired_permits(self):
        """Clean up expired permits"""
        now = datetime.utcnow()
        expired_permits = []
        
        for permit_id, permit in self.permits.items():
            if (permit.expires_at and 
                permit.expires_at <= now and 
                permit.status == PermitStatus.APPROVED):
                permit.status = PermitStatus.EXPIRED
                expired_permits.append(permit_id)
        
        return expired_permits
    
    def _is_safe_tool_usage(self, tool_name: str, parameters: Dict[str, Any]) -> bool:
        """
        Check if tool usage is safe for auto-approval
        
        Args:
            tool_name: Name of the tool
            parameters: Tool parameters
            
        Returns:
            bool: True if usage appears safe
        """
        # Basic safety checks
        if tool_name in ["file_delete", "system_command", "database_drop"]:
            return False
        
        # Check for dangerous parameters
        dangerous_patterns = [
            "rm -rf", "del /f", "DROP TABLE", "DELETE FROM",
            "shutdown", "reboot", "kill", "sudo"
        ]
        
        param_str = str(parameters).lower()
        for pattern in dangerous_patterns:
            if pattern.lower() in param_str:
                return False
        
        return True
    
    def get_permit_summary(self) -> Dict[str, Any]:
        """Get summary of permit activity"""
        total_permits = len(self.permits)
        pending_count = len(self.get_pending_permits())
        approved_count = sum(
            1 for p in self.permits.values() 
            if p.status == PermitStatus.APPROVED
        )
        denied_count = sum(
            1 for p in self.permits.values() 
            if p.status == PermitStatus.DENIED
        )
        
        # Count by risk level
        risk_counts = {}
        for permit in self.permits.values():
            risk = permit.risk_level.value
            risk_counts[risk] = risk_counts.get(risk, 0) + 1
        
        return {
            "total_permits": total_permits,
            "pending_permits": pending_count,
            "approved_permits": approved_count,
            "denied_permits": denied_count,
            "risk_levels": risk_counts,
            "auto_approve_enabled": self.auto_approve_low_risk
        }
