"""
RA9 Configuration Management

Centralized configuration using pydantic-settings for environment variable management.
Supports both development and production configurations with safe defaults.
"""

import os
from typing import Optional, Literal
from pydantic_settings import BaseSettings
from pydantic import Field


class RA9Config(BaseSettings):
    """RA9 application configuration"""
    
    # Event Bus Configuration
    event_bus_type: Literal["redis", "memory"] = Field(default="memory", env="EVENT_BUS_TYPE")
    redis_url: str = Field(default="redis://localhost:6379", env="REDIS_URL")
    
    # LLM Provider Configuration
    llm_provider: Literal["ollama", "gemini"] = Field(default="ollama", env="LLM_PROVIDER")
    
    # Ollama LLM Configuration
    ollama_host: str = Field(default="http://localhost:11434", env="OLLAMA_HOST")
    ollama_api_key: Optional[str] = Field(default=None, env="OLLAMA_API_KEY")
    ollama_model: str = Field(default="qwen3:8b", env="OLLAMA_MODEL")
    
    # Gemini LLM Configuration
    gemini_api_key: Optional[str] = Field(default=None, env="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.0-flash", env="GEMINI_MODEL")
    
    # Deterministic Mode
    deterministic_mode: bool = Field(default=False, env="DETERMINISTIC_MODE")
    
    # Security
    trace_secret: str = Field(default="dev-secret-change-in-production", env="TRACE_SECRET")
    
    # LLM Request Configuration
    max_retries: int = Field(default=3, env="MAX_RETRIES")
    timeout_ms: int = Field(default=60000, env="TIMEOUT_MS")
    
    # Job Configuration
    job_timeout_seconds: int = Field(default=300, env="JOB_TIMEOUT_SECONDS")  # 5 minutes
    max_concurrent_jobs: int = Field(default=20, env="MAX_CONCURRENT_JOBS")
    
    # Memory Configuration
    memory_consent_required: bool = Field(default=True, env="MEMORY_CONSENT_REQUIRED")
    tool_permit_required: bool = Field(default=True, env="TOOL_PERMIT_REQUIRED")
    
    # PII Redaction
    pii_redaction_enabled: bool = Field(default=True, env="PII_REDACTION_ENABLED")
    
    # Rate Limiting
    rate_limit_per_minute: int = Field(default=60, env="RATE_LIMIT_PER_MINUTE")
    token_budget_per_job: int = Field(default=10000, env="TOKEN_BUDGET_PER_JOB")
    
    # Database
    database_url: str = Field(default="sqlite:///ra9.db", env="DATABASE_URL")
    
    # Monitoring
    metrics_enabled: bool = Field(default=True, env="METRICS_ENABLED")
    prometheus_port: int = Field(default=8001, env="PROMETHEUS_PORT")
    
    # Smart NN Meta-Controller Configuration
    smartnn_enabled: bool = Field(default=False, env="SMARTNN_ENABLED")
    smartnn_canary_percentage: float = Field(default=0.0, env="SMARTNN_CANARY_PERCENTAGE", ge=0.0, le=1.0)
    smartnn_model_path: Optional[str] = Field(default=None, env="SMARTNN_MODEL_PATH")
    smartnn_reward_weight_correctness: float = Field(default=1.0, env="SMARTNN_REWARD_WEIGHT_CORRECTNESS")
    smartnn_reward_weight_latency: float = Field(default=0.5, env="SMARTNN_REWARD_WEIGHT_LATENCY")
    smartnn_reward_weight_cost: float = Field(default=0.3, env="SMARTNN_REWARD_WEIGHT_COST")
    smartnn_reward_weight_safety: float = Field(default=10.0, env="SMARTNN_REWARD_WEIGHT_SAFETY")
    smartnn_reward_weight_privacy: float = Field(default=10.0, env="SMARTNN_REWARD_WEIGHT_PRIVACY")
    smartnn_safety_strict_mode: bool = Field(default=True, env="SMARTNN_SAFETY_STRICT_MODE")

    # Semantic memory configuration
    semantic_model_name: str = Field(default="all-MiniLM-L6-v2", env="SEMANTIC_MODEL_NAME")
    semantic_index_path: str = Field(default="memory/semantic/index.bin", env="SEMANTIC_INDEX_PATH")
    semantic_db_path: str = Field(default="memory/semantic/meta.db", env="SEMANTIC_DB_PATH")
    semantic_top_k: int = Field(default=5, env="SEMANTIC_TOP_K")
    semantic_min_sim: float = Field(default=0.7, env="SEMANTIC_MIN_SIM")
    semantic_memory_threshold: float = Field(default=0.7, env="SEMANTIC_MEMORY_THRESHOLD", ge=0.0, le=1.0)
    """Importance score threshold (0.0-1.0) for writing to semantic memory.
    Memories with importance >= threshold are stored in long-term semantic memory.
    Memories with importance < threshold stay in Working Memory (CWM) only for the session."""
    
    # Adaptive key matching configuration
    key_similarity_threshold: float = Field(default=0.7, env="KEY_SIMILARITY_THRESHOLD", ge=0.0, le=1.0)
    """Semantic similarity threshold (0.0-1.0) for matching keys using embeddings.
    Keys with similarity >= threshold are considered matches."""
    
    key_relationship_threshold: float = Field(default=0.6, env="KEY_RELATIONSHIP_THRESHOLD", ge=0.0, le=1.0)
    """Learned relationship threshold (0.0-1.0) for matching keys using learned patterns.
    Relationships with weight >= threshold are considered valid."""
    
    key_learning_enabled: bool = Field(default=True, env="KEY_LEARNING_ENABLED")
    """Whether to enable adaptive key relationship learning.
    When enabled, the system learns key relationships from usage patterns."""
    
    key_relationship_db_path: str = Field(default="memory/key_relationships.db", env="KEY_RELATIONSHIP_DB_PATH")
    """Path to SQLite database for storing learned key relationships."""
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global config instance
config = RA9Config()


def get_config() -> RA9Config:
    """Get the global configuration instance"""
    return config


def is_development() -> bool:
    """Check if running in development mode"""
    return os.getenv("RA9_ENV", "development") == "development"


def is_production() -> bool:
    """Check if running in production mode"""
    return os.getenv("RA9_ENV", "development") == "production"
