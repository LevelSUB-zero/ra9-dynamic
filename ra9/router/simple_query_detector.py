"""
Simple Query Detector - Detects trivial queries that don't need full cognitive pipeline
"""

import re
from typing import Tuple

# Simple patterns that don't need multi-agent/council
SIMPLE_PATTERNS = [
    r"^(hi|hello|hey|greetings?|howdy)\s*$",
    r"^(thanks?|thank you|thx)\s*$",
    r"^(bye|goodbye|see ya|farewell)\s*$",
    r"^(ok|okay|k|sure|alright)\s*$",
    r"^(yes|yeah|yep|yup|no|nope|nah)\s*$",
]

# Simple memory write patterns (can be handled in fast path)
SIMPLE_MEMORY_WRITE_PATTERNS = [
    r"^my name is\s+[\w\s]+\s*(remember|save|store) it\s*[!.]*$",  # "my name is X remember it"
    r"^my name is\s+[\w\s]+\s*[!.]*$",  # "my name is X"
    r"^remember that?\s+[^!?.]{1,50}\s*[!.]*$",  # "remember that X" (short)
    r"^save this[:\s]+[^!?.]{1,50}\s*[!.]*$",  # "save this: X" (short)
]

# Patterns that need full pipeline
COMPLEX_PATTERNS = [
    r"\b(explain|analyze|compare|why|how|what.*is)\b",  # Complex questions
    r"\b(help|solve|calculate|design|create)\b",  # Problem solving
    r"\b(recall|what.*my|tell me.*remember)\b",  # Memory read queries (need full pipeline)
    r"\?$",  # Questions
]

def is_simple_query(text: str) -> Tuple[bool, str]:
    """
    Detect if a query is simple enough to skip full cognitive pipeline.
    
    Returns:
        Tuple of (is_simple: bool, reason: str)
    """
    text_orig = text.strip()
    text = text_orig.lower()
    
    if not text:
        return True, "empty_query"
    
    # Check for simple greetings/responses
    for pattern in SIMPLE_PATTERNS:
        if re.match(pattern, text):
            return True, "simple_greeting_response"
    
    # Check for simple memory write patterns
    for pattern in SIMPLE_MEMORY_WRITE_PATTERNS:
        if re.match(pattern, text):
            return True, "simple_memory_write"
    
    # Check if it's clearly a complex query
    for pattern in COMPLEX_PATTERNS:
        if re.search(pattern, text):
            return False, "complex_query_detected"
    
    # Short queries (< 3 words) are likely simple unless they match complex patterns
    word_count = len(text.split())
    if word_count <= 2:
        return True, "short_simple_query"
    
    # Default to complex for safety
    return False, "default_complex"

