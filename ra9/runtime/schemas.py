"""
JSON contract adapters for external <-> internal representations.
"""

from typing import Any
import datetime as _dt


def to_external_timestamp(ts: int) -> str:
    return _dt.datetime.utcfromtimestamp(ts).isoformat() + "Z"



