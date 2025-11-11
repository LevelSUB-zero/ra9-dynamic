"""
Central HMAC signing/verifying service (stub), to align with integration plan.
Use this to manage keys and rotate them. For now, delegate to Part D EvidenceVerifier.
"""

from typing import Tuple
from ra9.memory.part_d.evidence import EvidenceVerifier


class HMACService:
    def __init__(self) -> None:
        self._verifier = EvidenceVerifier()

    def sign(self, content: str, signer_id: str, evidence_type: str, source: str) -> str:
        obj = self._verifier.sign_evidence(content=content, signer_id=signer_id, evidence_type=evidence_type, source=source)
        return obj.signature

    def verify(self, payload) -> Tuple[bool, str]:
        res = self._verifier.verify_signature(payload)
        return res.valid, res.error or ""


