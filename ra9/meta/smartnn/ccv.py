"""
Contextual Continuity Vector (CCV)

Maintains a rolling buffer of recent reasoning embeddings to detect continuity and drift.
Produces compact summary features for the SmartNN state encoder.
"""

from collections import deque
from typing import Deque, List, Optional
import numpy as np


class CCVBuffer:
    """Rolling buffer of embeddings with continuity/drift features."""

    def __init__(self, maxlen: int = 5, embedding_dim: int = 128):
        self.maxlen = maxlen
        self.embedding_dim = embedding_dim
        self._buf: Deque[np.ndarray] = deque(maxlen=maxlen)

    def add(self, embedding: List[float]) -> None:
        arr = np.array(embedding, dtype=np.float32)
        if arr.shape[-1] != self.embedding_dim:
            # Pad or truncate to embedding_dim for safety
            if arr.shape[-1] < self.embedding_dim:
                padding = np.zeros(self.embedding_dim - arr.shape[-1], dtype=np.float32)
                arr = np.concatenate([arr, padding], axis=0)
            else:
                arr = arr[: self.embedding_dim]
        self._buf.append(arr)

    def summarize(self) -> List[float]:
        """Return compact CCV features: [mean_sim, last_gap, drift_rate, buffer_fill]."""
        if len(self._buf) == 0:
            return [0.0, 0.0, 0.0, 0.0]

        # Cosine similarity helper
        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            na = np.linalg.norm(a) + 1e-8
            nb = np.linalg.norm(b) + 1e-8
            return float(np.dot(a, b) / (na * nb))

        sims = []
        for i in range(1, len(self._buf)):
            sims.append(_cos(self._buf[i - 1], self._buf[i]))
        mean_sim = float(np.mean(sims)) if sims else 1.0
        last_gap = sims[-1] if sims else 1.0

        # Drift rate: std dev of sims (higher = unstable)
        drift_rate = float(np.std(sims)) if sims else 0.0

        buffer_fill = len(self._buf) / float(self.maxlen)
        return [mean_sim, last_gap, drift_rate, buffer_fill]

    def to_vector(self) -> List[float]:
        """Return a flat vector with summary features (4 values)."""
        return self.summarize()


