"""
Event Bus Module

Provides event publishing and subscription for streaming RA9 operations.
Supports both in-memory (development) and Redis (production) backends.
"""

from .bus import EventBus, EventBusInMemory, EventBusRedis, create_event_bus
from .schema import BaseEvent, JobStartedEvent, AgentTokenEvent, AgentFinishedEvent, CouncilVoteEvent, FinalizedEvent, ErrorEvent

__all__ = [
    "EventBus", "EventBusInMemory", "EventBusRedis", "create_event_bus",
    "BaseEvent", "JobStartedEvent", "AgentTokenEvent", "AgentFinishedEvent", 
    "CouncilVoteEvent", "FinalizedEvent", "ErrorEvent"
]
