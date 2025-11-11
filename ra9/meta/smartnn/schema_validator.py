"""
Schema Validator for Synthetic Data

Validates JSON examples against canonical schemas to ensure quality and replayability.
"""

import json
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import asdict


class SchemaValidator:
    """Validates synthetic examples against schemas"""
    
    @staticmethod
    def validate_episodic_item(item: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Validate episodic item schema"""
        required = ["memory_id", "user_id", "timestamp", "content", "type", "tags"]
        for field in required:
            if field not in item:
                return False, f"Missing required field: {field}"
        
        if item["type"] not in ["declarative", "interaction", "tool_result", "error_report", "system_event"]:
            return False, f"Invalid type: {item['type']}"
        
        if not isinstance(item["tags"], list):
            return False, "tags must be a list"
        
        return True, None
    
    @staticmethod
    def validate_semantic_fact(fact: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Validate semantic fact schema"""
        required = ["fact_id", "canonical_key", "value", "confidence"]
        for field in required:
            if field not in fact:
                return False, f"Missing required field: {field}"
        
        if not (0.0 <= fact["confidence"] <= 1.0):
            return False, "confidence must be between 0.0 and 1.0"
        
        return True, None
    
    @staticmethod
    def validate_example(example: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Validate complete synthetic example"""
        required = ["example_id", "query", "complexity"]
        for field in required:
            if field not in example:
                return False, f"Missing required field: {field}"
        
        # Validate memory items
        if "episodic_items" in example:
            for item in example["episodic_items"]:
                is_valid, error = SchemaValidator.validate_episodic_item(item)
                if not is_valid:
                    return False, f"Episodic item validation failed: {error}"
        
        if "semantic_facts" in example:
            for fact in example["semantic_facts"]:
                is_valid, error = SchemaValidator.validate_semantic_fact(fact)
                if not is_valid:
                    return False, f"Semantic fact validation failed: {error}"
        
        return True, None


def validate_training_example(example: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Validate training format example"""
    required = ["state", "action", "reward", "metadata"]
    for field in required:
        if field not in example:
            return False, f"Missing required field: {field}"
    
    if not isinstance(example["state"], list):
        return False, "state must be a list"
    
    if example["action"] is not None and not isinstance(example["action"], list):
        return False, "action must be a list or None"
    
    if not isinstance(example["reward"], dict):
        return False, "reward must be a dict"
    
    return True, None

