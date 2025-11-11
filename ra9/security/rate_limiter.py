"""
Rate Limiter

Implements rate limiting for API requests and resource usage.
"""

from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
from collections import defaultdict, deque
import time


@dataclass
class RateLimit:
    """Rate limit configuration"""
    requests_per_minute: int
    requests_per_hour: int
    requests_per_day: int
    burst_limit: int = 10
    window_size: int = 60  # seconds


@dataclass
class RateLimitStatus:
    """Current rate limit status"""
    allowed: bool
    remaining: int
    reset_time: datetime
    retry_after: Optional[int] = None


class RateLimiter:
    """Rate limiter with sliding window and token bucket algorithms"""
    
    def __init__(self):
        self.user_limits: Dict[str, RateLimit] = {}
        self.user_requests: Dict[str, deque] = defaultdict(deque)
        self.user_tokens: Dict[str, float] = {}
        self.default_limit = RateLimit(
            requests_per_minute=60,
            requests_per_hour=1000,
            requests_per_day=10000,
            burst_limit=20
        )
    
    def set_user_limit(self, user_id: str, limit: RateLimit):
        """Set rate limit for a specific user"""
        self.user_limits[user_id] = limit
    
    def check_rate_limit(
        self, 
        user_id: str, 
        request_size: int = 1
    ) -> RateLimitStatus:
        """
        Check if request is within rate limits
        
        Args:
            user_id: User identifier
            request_size: Size of the request (for token bucket)
            
        Returns:
            RateLimitStatus: Current rate limit status
        """
        limit = self.user_limits.get(user_id, self.default_limit)
        now = datetime.utcnow()
        
        # Clean old requests
        self._cleanup_old_requests(user_id, now)
        
        # Check sliding window limits
        window_allowed = self._check_sliding_window(user_id, limit, now)
        
        # Check token bucket
        bucket_allowed = self._check_token_bucket(user_id, limit, request_size, now)
        
        # Both must pass
        allowed = window_allowed and bucket_allowed
        
        if allowed:
            # Record the request
            self.user_requests[user_id].append(now)
            self._consume_tokens(user_id, limit, request_size)
        
        # Calculate remaining requests
        remaining = self._calculate_remaining(user_id, limit, now)
        
        # Calculate reset time
        reset_time = self._calculate_reset_time(user_id, limit, now)
        
        return RateLimitStatus(
            allowed=allowed,
            remaining=remaining,
            reset_time=reset_time,
            retry_after=None if allowed else int((reset_time - now).total_seconds())
        )
    
    def _cleanup_old_requests(self, user_id: str, now: datetime):
        """Remove old requests from tracking"""
        if user_id not in self.user_requests:
            return
        
        # Remove requests older than 24 hours
        cutoff = now - timedelta(hours=24)
        while (self.user_requests[user_id] and 
               self.user_requests[user_id][0] < cutoff):
            self.user_requests[user_id].popleft()
    
    def _check_sliding_window(self, user_id: str, limit: RateLimit, now: datetime) -> bool:
        """Check sliding window rate limits"""
        requests = self.user_requests[user_id]
        
        # Check per-minute limit
        minute_ago = now - timedelta(minutes=1)
        recent_requests = [req for req in requests if req > minute_ago]
        if len(recent_requests) >= limit.requests_per_minute:
            return False
        
        # Check per-hour limit
        hour_ago = now - timedelta(hours=1)
        recent_requests = [req for req in requests if req > hour_ago]
        if len(recent_requests) >= limit.requests_per_hour:
            return False
        
        # Check per-day limit
        day_ago = now - timedelta(days=1)
        recent_requests = [req for req in requests if req > day_ago]
        if len(recent_requests) >= limit.requests_per_day:
            return False
        
        return True
    
    def _check_token_bucket(self, user_id: str, limit: RateLimit, request_size: int, now: datetime) -> bool:
        """Check token bucket rate limits"""
        if user_id not in self.user_tokens:
            self.user_tokens[user_id] = float(limit.burst_limit)
        
        # Refill tokens based on time passed
        self._refill_tokens(user_id, limit, now)
        
        # Check if enough tokens available
        return self.user_tokens[user_id] >= request_size
    
    def _refill_tokens(self, user_id: str, limit: RateLimit, now: datetime):
        """Refill tokens based on time passed"""
        if user_id not in self.user_tokens:
            self.user_tokens[user_id] = float(limit.burst_limit)
            return
        
        # Calculate tokens to add based on time passed
        # This is a simplified implementation
        tokens_to_add = limit.requests_per_minute / 60.0  # tokens per second
        self.user_tokens[user_id] = min(
            limit.burst_limit,
            self.user_tokens[user_id] + tokens_to_add
        )
    
    def _consume_tokens(self, user_id: str, limit: RateLimit, request_size: int):
        """Consume tokens for a request"""
        if user_id in self.user_tokens:
            self.user_tokens[user_id] = max(0, self.user_tokens[user_id] - request_size)
    
    def _calculate_remaining(self, user_id: str, limit: RateLimit, now: datetime) -> int:
        """Calculate remaining requests in current window"""
        requests = self.user_requests[user_id]
        
        # Check per-minute remaining
        minute_ago = now - timedelta(minutes=1)
        recent_requests = [req for req in requests if req > minute_ago]
        minute_remaining = max(0, limit.requests_per_minute - len(recent_requests))
        
        # Check per-hour remaining
        hour_ago = now - timedelta(hours=1)
        recent_requests = [req for req in requests if req > hour_ago]
        hour_remaining = max(0, limit.requests_per_hour - len(recent_requests))
        
        # Check per-day remaining
        day_ago = now - timedelta(days=1)
        recent_requests = [req for req in requests if req > day_ago]
        day_remaining = max(0, limit.requests_per_day - len(recent_requests))
        
        # Return the most restrictive limit
        return min(minute_remaining, hour_remaining, day_remaining)
    
    def _calculate_reset_time(self, user_id: str, limit: RateLimit, now: datetime) -> datetime:
        """Calculate when rate limits reset"""
        requests = self.user_requests[user_id]
        
        if not requests:
            return now + timedelta(minutes=1)
        
        # Find the oldest request in the current window
        oldest_request = min(requests)
        
        # Reset time is when the oldest request expires from the window
        if limit.requests_per_minute > 0:
            return oldest_request + timedelta(minutes=1)
        elif limit.requests_per_hour > 0:
            return oldest_request + timedelta(hours=1)
        else:
            return oldest_request + timedelta(days=1)
    
    def get_user_stats(self, user_id: str) -> Dict[str, Any]:
        """Get rate limit statistics for a user"""
        limit = self.user_limits.get(user_id, self.default_limit)
        now = datetime.utcnow()
        
        requests = self.user_requests[user_id]
        
        # Count requests in different windows
        minute_ago = now - timedelta(minutes=1)
        hour_ago = now - timedelta(hours=1)
        day_ago = now - timedelta(days=1)
        
        minute_count = len([req for req in requests if req > minute_ago])
        hour_count = len([req for req in requests if req > hour_ago])
        day_count = len([req for req in requests if req > day_ago])
        
        return {
            "user_id": user_id,
            "requests_last_minute": minute_count,
            "requests_last_hour": hour_count,
            "requests_last_day": day_count,
            "limit_per_minute": limit.requests_per_minute,
            "limit_per_hour": limit.requests_per_hour,
            "limit_per_day": limit.requests_per_day,
            "tokens_available": self.user_tokens.get(user_id, 0),
            "burst_limit": limit.burst_limit
        }
    
    def reset_user_limits(self, user_id: str):
        """Reset rate limits for a user"""
        if user_id in self.user_requests:
            del self.user_requests[user_id]
        if user_id in self.user_tokens:
            del self.user_tokens[user_id]
    
    def get_global_stats(self) -> Dict[str, Any]:
        """Get global rate limiting statistics"""
        total_users = len(self.user_requests)
        total_requests = sum(len(requests) for requests in self.user_requests.values())
        
        return {
            "total_users": total_users,
            "total_requests": total_requests,
            "average_requests_per_user": total_requests / max(1, total_users),
            "active_limits": len(self.user_limits)
        }
