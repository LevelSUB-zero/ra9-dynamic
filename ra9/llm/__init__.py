"""
LLM Adapter Module

Provides unified interface for LLM operations including streaming generation,
embeddings, and model information retrieval.
"""

from .adapter import LLMAdapter, create_llm_adapter

__all__ = ["LLMAdapter", "create_llm_adapter"]
