"""
Replay Engine Data Models

Pydantic models for replay requests, results, and configuration.
"""

from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field
from datetime import datetime


class ReplayConfig(BaseModel):
    """Configuration for replay execution"""
    deterministic_mode: bool = Field(default=True, description="Enable deterministic mode")
    preserve_seeds: bool = Field(default=True, description="Preserve original random seeds")
    model_versions: Dict[str, str] = Field(default_factory=dict, description="Model version constraints")
    timeout_seconds: int = Field(default=300, description="Replay timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum retry attempts")


class ReplayRequest(BaseModel):
    """Request to replay a stored trace"""
    reflective_id: str = Field(..., description="ID of the reflective log to replay")
    replay_config: Optional[ReplayConfig] = Field(default=None, description="Replay configuration")
    new_job_id: Optional[str] = Field(default=None, description="New job ID for replay")
    user_id: Optional[str] = Field(default=None, description="Override user ID")
    session_id: Optional[str] = Field(default=None, description="Override session ID")


class ReplayResult(BaseModel):
    """Result of a replay execution"""
    replay_job_id: str = Field(..., description="Job ID of the replay")
    original_job_id: str = Field(..., description="Original job ID")
    reflective_id: str = Field(..., description="Reflective log ID")
    success: bool = Field(..., description="Whether replay succeeded")
    fidelity_score: float = Field(..., description="Replay fidelity (0.0-1.0)")
    differences: List[Dict[str, Any]] = Field(default_factory=list, description="Differences found")
    execution_time_ms: int = Field(..., description="Replay execution time in milliseconds")
    error_message: Optional[str] = Field(default=None, description="Error message if failed")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Replay timestamp")


class ReplayComparison(BaseModel):
    """Comparison between original and replay results"""
    field: str = Field(..., description="Field name being compared")
    original_value: Any = Field(..., description="Original value")
    replay_value: Any = Field(..., description="Replay value")
    match: bool = Field(..., description="Whether values match")
    difference_type: str = Field(..., description="Type of difference (exact, tolerance, type)")
    tolerance: Optional[float] = Field(default=None, description="Tolerance for numeric comparisons")


class ReplayMetrics(BaseModel):
    """Metrics for replay performance and fidelity"""
    total_events: int = Field(..., description="Total events in original trace")
    replayed_events: int = Field(..., description="Events successfully replayed")
    event_fidelity: float = Field(..., description="Event replay fidelity")
    token_fidelity: float = Field(..., description="Token-level fidelity")
    score_fidelity: float = Field(..., description="Score comparison fidelity")
    timing_fidelity: float = Field(..., description="Timing comparison fidelity")
    overall_fidelity: float = Field(..., description="Overall replay fidelity")
