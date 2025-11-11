"""
Confidence Calibration Model

Calibrates agent confidence scores using Platt scaling or isotonic regression.
"""

from typing import Dict, Any, Optional, List
import numpy as np

# Optional sklearn imports (for calibration models)
try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class ConfidenceCalibrator:
    """Calibrates agent confidence scores with adaptive thresholds.

    Adaptive logic:
    - Uses optional context entropy to tighten/relax confidence.
    - Uses council feedback to correct over/under-confidence per agent-family.
    """
    
    def __init__(self, method: str = "platt"):
        """
        Args:
            method: Calibration method ("platt" or "isotonic")
        """
        self.method = method
        self.calibrators = {}  # Per-agent-family calibrators
    
    def calibrate(self, agent_output: Any, features: Dict[str, Any]) -> float:
        """
        Calibrate confidence score for an agent output
        
        Args:
            agent_output: AgentOutput object or dict with 'agent_confidence'
            features: Dict with calibration features:
                - raw_confidence: float
                - agent_id: str
                - token_length: int
                - verifier_hits: int
                - memory_evidence_count: int
                - response_coherence: float
                
        Returns:
            Calibrated confidence score [0, 1]
        """
        raw_confidence = features.get("raw_confidence", 0.5)
        
        # Optional learned calibrator application (Platt/Isotonic)
        agent_id = features.get("agent_id", "unknown")
        agent_family = self._get_agent_family(agent_id)
        calibrated = raw_confidence

        if agent_family in self.calibrators:
            try:
                calibrated = float(self.calibrators[agent_family].predict_proba([[raw_confidence]])[0][1])
            except Exception:
                calibrated = raw_confidence

        # Adaptive adjustment based on context entropy and council feedback
        # Expect optional keys in features:
        # - context_entropy: float in [0, +inf) (higher = more uncertain context)
        # - council_bias: float in [-1, 1] (negative=historically overconfident, positive=underconfident)
        # - verifier_hits: int
        context_entropy = float(features.get("context_entropy", 0.0))
        council_bias = float(features.get("council_bias", 0.0))
        verifier_hits = int(features.get("verifier_hits", 0))

        # Entropy gate: when entropy high, be conservative; when low, allow stronger confidence
        # Map entropy via sigmoid-like squashing for stability
        entropy_factor = 1.0 / (1.0 + np.exp(-(0.5 - min(context_entropy, 5.0))))
        # entropy_factor in (0,1); high entropy -> factor ~ <0.5 (downscale), low entropy -> >0.5

        # Council bias correction: small additive shift to counter systematic miscalibration
        # Negative bias (overconfident) -> subtract; positive (underconfident) -> add
        bias_correction = 0.05 * council_bias

        # Verifier support slightly boosts confidence
        verifier_boost = min(verifier_hits, 5) * 0.01

        adjusted = calibrated
        # Scale toward center based on entropy (shrink when high entropy)
        adjusted = 0.5 + (adjusted - 0.5) * (0.5 + 0.5 * (1.0 - entropy_factor))
        # Apply bias correction and verifier boost
        adjusted = adjusted + bias_correction + verifier_boost

        # Clamp to [0,1]
        adjusted = float(max(0.0, min(1.0, adjusted)))
        return adjusted
    
    def train_calibrator(self, 
                        agent_id: str,
                        raw_confidences: List[float],
                        true_correctness: List[bool]):
        """
        Train calibrator for an agent
        
        Args:
            agent_id: Agent identifier
            raw_confidences: List of raw confidence scores
            true_correctness: List of true correctness labels
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for calibration training. Install with: pip install scikit-learn")
        
        agent_family = self._get_agent_family(agent_id)
        
        X = np.array(raw_confidences).reshape(-1, 1)
        y = np.array(true_correctness, dtype=int)
        
        if self.method == "platt":
            calibrator = LogisticRegression()
            calibrator.fit(X, y)
        elif self.method == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(X, y)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        
        self.calibrators[agent_family] = calibrator
    
    def _get_agent_family(self, agent_id: str) -> str:
        """Get agent family from agent ID"""
        # Simple heuristic: extract base name before version
        parts = agent_id.split("_")
        if len(parts) >= 2:
            return "_".join(parts[:-1])
        return agent_id

