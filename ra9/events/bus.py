"""
Event Bus Implementation

Provides event publishing and subscription with support for both in-memory
(development) and Redis (production) backends.
"""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from typing import AsyncGenerator, Dict, Any, Optional
from collections import defaultdict, deque

from ra9.config import get_config
from ra9.events.schema import BaseEvent, parse_event


class EventBus(ABC):
    """Abstract event bus interface"""
    
    @abstractmethod
    async def publish(self, event_type: str, job_id: str, payload: Dict[str, Any]) -> None:
        """Publish an event"""
        pass
    
    @abstractmethod
    async def subscribe(self, job_id: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Subscribe to events for a job"""
        pass
    
    @abstractmethod
    async def close(self) -> None:
        """Close the event bus"""
        pass


class EventBusInMemory(EventBus):
    """In-memory event bus for development"""
    
    def __init__(self):
        self._queues: Dict[str, asyncio.Queue] = defaultdict(lambda: asyncio.Queue())
        self._subscribers: Dict[str, set] = defaultdict(set)
        self._closed = False
    
    async def publish(self, event_type: str, job_id: str, payload: Dict[str, Any]) -> None:
        """Publish event to in-memory queue"""
        if self._closed:
            return
        
        event = {
            "event_type": event_type,
            "job_id": job_id,
            "timestamp": time.time(),
            "payload": payload
        }
        
        # Add to job-specific queue
        await self._queues[job_id].put(event)
        
        # Notify all subscribers for this job
        for subscriber in self._subscribers[job_id]:
            try:
                await subscriber.put(event)
            except:
                # Remove dead subscribers
                self._subscribers[job_id].discard(subscriber)
    
    async def subscribe(self, job_id: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Subscribe to events for a job"""
        if self._closed:
            return
        
        # Create subscriber queue
        subscriber_queue = asyncio.Queue()
        self._subscribers[job_id].add(subscriber_queue)
        
        try:
            while not self._closed:
                try:
                    # Wait for event with timeout
                    event = await asyncio.wait_for(
                        subscriber_queue.get(), 
                        timeout=1.0
                    )
                    yield event
                except asyncio.TimeoutError:
                    # Check if we should continue
                    continue
                except asyncio.CancelledError:
                    break
        finally:
            # Clean up subscriber
            self._subscribers[job_id].discard(subscriber_queue)
    
    async def close(self) -> None:
        """Close the event bus"""
        self._closed = True
        
        # Clear all queues
        for queue in self._queues.values():
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
        
        # Clear subscribers
        for subscribers in self._subscribers.values():
            subscribers.clear()


class EventBusRedis(EventBus):
    """Redis-based event bus for production"""
    
    def __init__(self, redis_url: str = None):
        self.redis_url = redis_url or get_config().redis_url
        self._redis = None
        self._closed = False
    
    async def _ensure_redis(self):
        """Ensure Redis connection is established"""
        if self._redis is None:
            try:
                import redis.asyncio as redis
                self._redis = redis.from_url(self.redis_url, decode_responses=True)
                await self._redis.ping()
            except ImportError:
                raise RuntimeError("redis package not installed. Install with: pip install redis")
            except Exception as e:
                raise RuntimeError(f"Failed to connect to Redis: {e}")
    
    async def publish(self, event_type: str, job_id: str, payload: Dict[str, Any]) -> None:
        """Publish event to Redis stream"""
        if self._closed:
            return
        
        await self._ensure_redis()
        
        event = {
            "event_type": event_type,
            "job_id": job_id,
            "timestamp": str(time.time()),
            "payload": json.dumps(payload)
        }
        
        # Add to Redis stream
        stream_key = f"stream:job_{job_id}"
        await self._redis.xadd(stream_key, event)
        
        # Set TTL on stream (24 hours)
        await self._redis.expire(stream_key, 86400)
    
    async def subscribe(self, job_id: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Subscribe to Redis stream for a job"""
        if self._closed:
            return
        
        await self._ensure_redis()
        
        stream_key = f"stream:job_{job_id}"
        last_id = "0"
        
        while not self._closed:
            try:
                # Read from stream
                messages = await self._redis.xread(
                    {stream_key: last_id},
                    count=10,
                    block=1000  # 1 second block
                )
                
                for stream, msgs in messages:
                    for msg_id, fields in msgs:
                        event = {
                            "event_type": fields["event_type"],
                            "job_id": fields["job_id"],
                            "timestamp": fields["timestamp"],
                            "payload": json.loads(fields["payload"])
                        }
                        yield event
                        last_id = msg_id
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                # Log error and continue
                print(f"Redis subscription error: {e}")
                await asyncio.sleep(1)
    
    async def close(self) -> None:
        """Close Redis connection"""
        self._closed = True
        if self._redis:
            await self._redis.close()


def create_event_bus() -> EventBus:
    """Factory function to create event bus based on configuration"""
    config = get_config()
    
    if config.event_bus_type == "redis":
        return EventBusRedis()
    else:
        return EventBusInMemory()
