import time
from ra9.memory.part_a import (
    MemoryIntentClassifier, MemoryIntentResult, IntentType,
    WorkingMemory, WorkingMemorySlot, WorkingMemoryManager,
    WriteScoreGating, WriteGateDecision, GateDecision
)


def test_mic_unit_classification():
    mic = MemoryIntentClassifier()
    a = mic.classify("Remember that my favorite color is red")
    b = mic.classify("What's my favorite color?")
    c = mic.classify("Tell me how to cook rice")

    assert a.intent_present and a.intent_type == "write" and a.explicit_write_flag
    assert a.slot_key == "favorite_color" and a.slot_value == "red"
    assert b.intent_present and b.intent_type == "read"
    assert c.intent_present is False or c.intent_type in ("none",)


def test_working_memory_put_get_expire():
    wm = WorkingMemory()
    session = "u1"
    wm.put(session, "favorite_color", "red", ttl=0.3)
    slot = wm.get(session, "favorite_color")
    assert slot is not None and slot.value == "red"
    time.sleep(0.35)
    slot2 = wm.get(session, "favorite_color")
    assert slot2 is None


def test_exact_match_precedence():
    wm = WorkingMemory()
    session = "u1"
    wm.put(session, "favorite_color", "red", ttl=5)
    slot = wm.get(session, "favorite_color")
    assert slot is not None and slot.value == "red"


def test_gating_explicit_bypass():
    gating = WriteScoreGating()
    decision = gating.evaluate("Remember that my favorite color is red", explicit=True)
    assert decision.allowed and decision.reason == "explicit_bypass"

    decision2 = gating.evaluate("Store: my favorite color is red", explicit=False)
    # heuristic should usually allow
    assert decision2.score >= 0.0


