"""
Cognitive Memory Intent Classifier (MIC) - Part A

Uses LLM reasoning to understand user intent, not hardcoded patterns.
This is the true cognitive approach for RA9.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any
import json
import asyncio

from ra9.llm.adapter import create_llm_adapter
from ra9.config import get_config


@dataclass
class MemoryIntentResult:
    """Result from memory intent classification."""
    intent_present: bool
    intent_type: str  # "none", "read", "write", "update", "delete"
    confidence: float
    explicit_write_flag: bool
    slot_key: Optional[str] = None
    slot_value: Optional[str] = None
    extracted_entities: Optional[Dict[str, str]] = None
    confirmation_required: bool = False
    reasoning: Optional[str] = None  # Why did the classifier decide this?


class CognitiveMemoryIntentClassifier:
    """
    Cognitive Memory Intent Classifier that uses LLM reasoning.
    
    This is the proper RA9 approach - understanding intent through semantic
    reasoning, not pattern matching.
    
    Contract:
        - classify(text: str, context: Optional[Dict] = None) -> MemoryIntentResult
        - classify_async(text: str, context: Optional[Dict] = None) -> MemoryIntentResult
    """
    
    INTENT_CLASSIFICATION_PROMPT = """You are a cognitive intent classifier for RA9, an intelligent memory system.

Analyze the user's query and determine their memory intent. Consider:
1. Are they trying to TELL the system something to remember? (WRITE)
2. Are they trying to ASK what the system remembers? (READ)
3. Are they trying to UPDATE or CHANGE something previously stored? (UPDATE)
4. Are they trying to FORGET or DELETE something? (DELETE)
5. Is this just a general query with no memory operations? (NONE)

Query: "{query}"

Previous context (if any):
{context}

Analyze the query semantically. Consider:
- The user's intent may be implicit (e.g., "I like pizza" is a WRITE, not just a statement)
- Statements about current activities are WRITE (e.g., "lets work on my homework" → WRITE with slot_key="project" or "task", slot_value="homework")
- Questions like "what did I tell you about X" or "what are we working on" are READ intents
- Direct requests like "remember that..." are explicit WRITE
- Corrections like "actually, my name is..." are UPDATE
- Context-setting statements (e.g., "I'm working on X", "we're doing Y") should be WRITE with appropriate slot_key

Respond with JSON only:
{{
    "intent_type": "read|write|update|delete|none",
    "confidence": 0.0-1.0,
    "explicit_write": true|false,
    "slot_key": "the key/entity being referenced (e.g., 'name', 'favorite_color', 'preference') or null",
    "slot_value": "the value being stored (for write/update) or null",
    "reasoning": "brief explanation of why you classified it this way"
}}

Be intelligent and context-aware. Don't rely on exact phrase matches."""

    def __init__(self):
        self.config = get_config()
        self._llm_adapter = None
    
    def _extract_last_valid_json(self, text: str) -> Dict[str, Any]:
        """Extract the last valid JSON object from possibly noisy/fenced text."""
        if not text:
            raise ValueError("empty response")
        # Remove common code fences
        cleaned = text.replace("```json", "").replace("```", "").strip()
        # Try to find multiple JSON objects and return the last valid one
        candidates: list[str] = []
        buf = []
        depth = 0
        for ch in cleaned:
            if ch == '{':
                depth += 1
            if depth > 0:
                buf.append(ch)
            if ch == '}':
                depth -= 1
                if depth == 0 and buf:
                    candidates.append(''.join(buf))
                    buf = []
        # Fallback to full cleaned text
        if not candidates and cleaned.startswith('{') and cleaned.endswith('}'):
            candidates = [cleaned]
        # Try candidates from last to first
        for json_str in reversed(candidates):
            try:
                return json.loads(json_str)
            except Exception:
                continue
        # As a last resort, attempt to find the first and last brace in cleaned
        start = cleaned.find('{')
        end = cleaned.rfind('}')
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start:end+1])
        raise ValueError("No valid JSON found")
    
    def _get_llm_adapter(self):
        """Lazy load LLM adapter"""
        if self._llm_adapter is None:
            self._llm_adapter = create_llm_adapter()
        return self._llm_adapter
    
    async def classify_async(self, text: str, context: Optional[Dict[str, Any]] = None) -> MemoryIntentResult:
        """
        Classify memory intent using cognitive reasoning.
        
        Args:
            text: User query text
            context: Optional context (previous conversation, user history, etc.)
            
        Returns:
            MemoryIntentResult with cognitive classification
        """
        if not text or not text.strip():
            return MemoryIntentResult(
                intent_present=False,
                intent_type="none",
                confidence=0.0,
                explicit_write_flag=False,
                reasoning="Empty query"
            )
        
        # Build context string
        context_str = "None"
        if context:
            context_items = []
            if context.get("previous_query"):
                context_items.append(f"Previous query: {context['previous_query']}")
            if context.get("session_memory"):
                context_items.append(f"Session memory: {context['session_memory']}")
            
            # Add SNN memory routing hint if available
            snn_hint = context.get("snn_memory_hint")
            if snn_hint:
                should_fetch = snn_hint.get("should_fetch_memory", False)
                hint_confidence = snn_hint.get("confidence", 0.5)
                context_items.append(
                    f"SmartNN routing hint: {'suggests memory fetch needed' if should_fetch else 'suggests no memory needed'} "
                    f"(confidence: {hint_confidence:.2f})"
                )
            
            if context_items:
                context_str = "\n".join(context_items)
        
        # Create prompt
        prompt = self.INTENT_CLASSIFICATION_PROMPT.format(
            query=text,
            context=context_str
        )
        
        try:
            # Get LLM response
            llm = self._get_llm_adapter()
            model = self.config.gemini_model if self.config.llm_provider == "gemini" else self.config.ollama_model
            
            # Generate classification
            response_text = ""
            async for token in llm.generate_stream(
                prompt=prompt,
                model=model,
                params={"temperature": 0.1},  # Low temperature for consistent classification
                seed=None
            ):
                response_text += token
            
            # Parse JSON response robustly (handles code fences and multiple JSON blocks)
            result = self._extract_last_valid_json(response_text)
            
            # Build MemoryIntentResult
            intent_type = result.get("intent_type", "none").lower()
            confidence = float(result.get("confidence", 0.5))
            explicit_write = bool(result.get("explicit_write", False))
            slot_key = result.get("slot_key")
            slot_value = result.get("slot_value")
            reasoning = result.get("reasoning", "Cognitive analysis")
            
            # Normalize intent_type
            if intent_type not in ["read", "write", "update", "delete", "none"]:
                intent_type = "none"

            # Post-LLM semantic fallback: infer WRITE for common declaratives (e.g., "I'm reading the book X")
            if intent_type == "none":
                text_l = text.lower()
                import re
                # Reading pattern with quotes
                m = re.search(r"(?:i(?:'m| am)\s+)?reading\s+(?:the\s+)?book\s*[\"\“]([^\"\”]+)[\"\”]", text, flags=re.IGNORECASE)
                if not m:
                    # Reading pattern without quotes (grab up to punctuation)
                    m2 = re.search(r"(?:i(?:'m| am)\s+)?reading\s+(?:the\s+)?book\s+([A-Za-z0-9\-:;'\s]{2,})", text, flags=re.IGNORECASE)
                    if m2:
                        extracted = m2.group(1).strip()
                        # Trim trailing punctuation
                        extracted = re.sub(r"[\.\!\?\"]+$", "", extracted).strip()
                        if extracted:
                            intent_type = "write"
                            slot_key = slot_key or "book"
                            slot_value = slot_value or extracted
                            reasoning = "Inferred implicit WRITE: reading-the-book pattern detected"
                            confidence = max(confidence, 0.8)
                else:
                    extracted = m.group(1).strip()
                    if extracted:
                        intent_type = "write"
                        slot_key = slot_key or "book"
                        slot_value = slot_value or extracted
                        reasoning = "Inferred implicit WRITE: reading-the-book pattern detected"
                        confidence = max(confidence, 0.85)
            
            # Apply SNN memory hint boosting if provided
            snn_hint = (context or {}).get("snn_memory_hint") if context else None
            if snn_hint and isinstance(snn_hint, dict):
                should_fetch = bool(snn_hint.get("should_fetch_memory", False))
                if should_fetch and intent_type == "write":
                    confidence = min(0.95, max(confidence, 0.7) + 0.1)
                if should_fetch and intent_type == "read":
                    confidence = min(0.95, max(confidence, 0.7) + 0.05)

            return MemoryIntentResult(
                intent_present=intent_type != "none",
                intent_type=intent_type,
                confidence=confidence,
                explicit_write_flag=explicit_write,
                slot_key=slot_key,
                slot_value=slot_value,
                reasoning=reasoning
            )
            
        except Exception as e:
            # Fallback to simple heuristic if LLM fails
            return self._fallback_classify(text)
    
    def classify(self, text: str, context: Optional[Dict[str, Any]] = None) -> MemoryIntentResult:
        """
        Synchronous wrapper for classify_async
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If loop is already running, use a thread pool
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(self._run_in_new_loop, text, context)
                    return future.result()
            else:
                return loop.run_until_complete(self.classify_async(text, context))
        except RuntimeError:
            # No event loop, create new one
            return self._run_in_new_loop(text, context)
    
    def _run_in_new_loop(self, text: str, context: Optional[Dict[str, Any]] = None) -> MemoryIntentResult:
        """Run async classification in a new event loop"""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self.classify_async(text, context))
        finally:
            loop.close()
    
    def _fallback_classify(self, text: str) -> MemoryIntentResult:
        """
        Fallback classification if LLM fails.
        This should rarely be used - it's just a safety net.
        Uses dynamic confidence based on keyword strength instead of hardcoded 0.5.
        """
        text_lower = text.lower().strip()
        
        # Very basic heuristics as fallback only
        # Calculate confidence based on keyword strength
        write_keywords = ["remember", "save", "store", "note", "tell you", "my name is"]
        read_keywords = ["what", "tell me", "do you remember", "recall", "what did i"]
        
        write_count = sum(1 for word in write_keywords if word in text_lower)
        read_count = sum(1 for word in read_keywords if word in text_lower)
        
        if write_count > 0:
            # Confidence based on how many write keywords found (0.7-0.95)
            confidence = min(0.95, 0.7 + (write_count * 0.08))
            return MemoryIntentResult(
                intent_present=True,
                intent_type="write",
                confidence=confidence,
                explicit_write_flag=True,
                reasoning=f"Fallback heuristic: contains {write_count} write keyword(s) - confidence {confidence:.2f}"
            )
        elif read_count > 0:
            # Confidence based on how many read keywords found (0.65-0.9)
            confidence = min(0.9, 0.65 + (read_count * 0.08))
            return MemoryIntentResult(
                intent_present=True,
                intent_type="read",
                confidence=confidence,
                explicit_write_flag=False,
                reasoning=f"Fallback heuristic: contains {read_count} read keyword(s) - confidence {confidence:.2f}"
            )
        else:
            return MemoryIntentResult(
                intent_present=False,
                intent_type="none",
                confidence=0.3,
                explicit_write_flag=False,
                reasoning="Fallback heuristic: no clear intent"
            )


# Export both old and new classifiers for backwards compatibility
# The router should use CognitiveMemoryIntentClassifier
MemoryIntentClassifier = CognitiveMemoryIntentClassifier

