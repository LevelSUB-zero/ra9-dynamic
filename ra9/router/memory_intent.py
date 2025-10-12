from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Dict


@dataclass
class MemoryIntentResult:
    intent_present: bool
    intent_type: str
    confidence: float
    explicit_write_flag: bool
    slot_key: Optional[str] = None
    slot_value: Optional[str] = None


class MemoryIntentClassifier:
    """Lightweight, deterministic Memory Intent Classifier (MIC).

    Contract:
      - classify(text: str) -> MemoryIntentResult
        returns fields {intent_present, intent_type, confidence, explicit_write_flag}
    """

    WRITE_PATTERNS = [
        r"\bremember that\b",
        r"\bsave (this|that|it)\b",
        r"\bstore\b",
        r"\bnote that\b",
    ]

    READ_PATTERNS = [
        r"\bwhat(?:'s| is) my\b",
        r"\bdo you remember\b",
        r"\brecall\b",
    ]

    KEY_EXTRACTORS = [
        # favorite color
        (r"my favorite color is\s+(?P<val>[a-zA-Z]+)\b", "favorite_color"),
    ]

    QUESTION_KEY_HINTS: Dict[str, str] = {
        # question text hint -> slot key
        "what's my favorite color": "favorite_color",
        "what is my favorite color": "favorite_color",
    }

    def classify(self, text: str) -> MemoryIntentResult:
        t = (text or "").strip().lower()
        if not t:
            return MemoryIntentResult(False, "none", 0.0, False)

        # Detect explicit writes
        explicit = any(re.search(p, t) for p in self.WRITE_PATTERNS)

        # Extract simple key/value for canonical slots when present
        slot_key: Optional[str] = None
        slot_value: Optional[str] = None
        for pattern, key in self.KEY_EXTRACTORS:
            m = re.search(pattern, t)
            if m:
                slot_key = key
                slot_value = (m.groupdict().get("val") or "").strip()
                break

        # Detect read intent
        is_read = any(re.search(p, t) for p in self.READ_PATTERNS)
        if not is_read:
            # also check hint map
            for hint, key in self.QUESTION_KEY_HINTS.items():
                if hint in t:
                    is_read = True
                    if slot_key is None:
                        slot_key = key
                    break

        if explicit or slot_key and slot_value:
            # Likely a write intent if explicit or key=value seen
            return MemoryIntentResult(True, "write", 0.95 if explicit else 0.8, explicit, slot_key, slot_value)

        if is_read:
            return MemoryIntentResult(True, "read", 0.9, False, slot_key, None)

        return MemoryIntentResult(False, "none", 0.2, False)


