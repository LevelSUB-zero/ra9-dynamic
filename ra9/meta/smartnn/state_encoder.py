"""
State Feature Extractor for Smart NN Meta-Controller

Extracts compact feature vectors from query, context, APT stats, memory,
and system state for use as input to the neural policy.
"""

import re
import hashlib
import time
from typing import Dict, List, Any, Optional
import numpy as np

try:
    from .keywords import CREATIVE_KEYWORDS, EMOTIONAL_KEYWORDS, STRATEGY_KEYWORDS, LOGIC_KEYWORDS
except Exception:
    CREATIVE_KEYWORDS, EMOTIONAL_KEYWORDS, STRATEGY_KEYWORDS, LOGIC_KEYWORDS = [], [], [], []

class StateEncoder:
    """Encodes pipeline state into compact feature vector for Smart NN"""
    
    def __init__(self, intent_embedding_dim: int = 128):
        """
        Args:
            intent_embedding_dim: Dimension for intent embeddings (default 128)
        """
        self.intent_embedding_dim = intent_embedding_dim
    
    def encode(self, 
               query: str,
               context: Dict[str, Any],
               mode: str = "concise",
               user_id: Optional[str] = None,
               previous_coherence: Optional[float] = None,
               previous_repair_count: Optional[int] = None,
               system_load: Optional[float] = None,
               safety_flags: Optional[Dict[str, bool]] = None) -> np.ndarray:
        """
        Encode complete state into feature vector
        
        Args:
            query: User query text
            context: Context snapshot dict from MemoryManager
            mode: Processing mode (concise/deep/planner)
            user_id: User identifier
            previous_coherence: Coherence score from previous iteration (if exists)
            previous_repair_count: Number of repair iterations from previous run
            system_load: Current system load (0.0-1.0)
            safety_flags: Dict with safety-related flags
            
        Returns:
            Feature vector as numpy array
        """
        features = []
        
        # === Query Features ===
        query_features = self._extract_query_features(query, mode)
        features.extend(query_features)
        
        # === Context & Memory Features ===
        memory_features = self._extract_memory_features(context)
        features.extend(memory_features)
        
        # === APT/Agent Stats Features ===
        # For now, we'll use placeholder values - in production these would come from APT
        apt_features = self._extract_apt_features(context.get("apt_stats", {}))
        features.extend(apt_features)
        
        # === System Resources Features ===
        system_features = self._extract_system_features(
            context.get("available_budget", {}),
            system_load
        )
        features.extend(system_features)
        
        # === Meta-State Features ===
        meta_features = self._extract_meta_features(
            previous_coherence,
            previous_repair_count,
            context.get("user_preferences", {})
        )
        features.extend(meta_features)
        
        # === CCV (Contextual Continuity Vector) Features ===
        # Allow upstream to provide CCV summary in context under key "ccv_features"
        ccv_features = context.get("ccv_features")
        if isinstance(ccv_features, list):
            # Expecting [mean_sim, last_gap, drift_rate, buffer_fill]
            features.extend([float(x) for x in ccv_features[:4]] + [0.0] * max(0, 4 - len(ccv_features)))
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])
        
        # === Safety Features ===
        safety_features = self._extract_safety_features(
            safety_flags or {},
            query
        )
        features.extend(safety_features)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_query_features(self, query: str, mode: str) -> List[float]:
        """Extract query-related features"""
        features = []
        
        # Basic stats
        features.append(len(query))  # Length in chars
        features.append(len(query.split()))  # Token count (word count)
        
        # Question words
        question_words = ['what', 'who', 'where', 'when', 'why', 'how', 'which', 'whose']
        features.append(sum(1 for word in question_words if word in query.lower()))
        
        # Imperative markers
        imperative_markers = ['please', 'can you', 'help', 'do', 'make', 'create', 'tell me']
        features.append(sum(1 for marker in imperative_markers if marker in query.lower()))
        
        # Personal pronouns
        personal_pronouns = ['i', 'my', 'me', 'you', 'your', 'we', 'our']
        features.append(sum(1 for pronoun in personal_pronouns if pronoun in query.lower()))
        
        # Math/symbols presence
        has_math = bool(re.search(r'[\d+\-*/=<>≤≥]', query))
        features.append(1.0 if has_math else 0.0)
        
        # Agent-type keyword features (counts) and explicit hints (binary)
        ql = query.lower()
        creative_keywords = CREATIVE_KEYWORDS or ["story", "poem", "write", "creative", "imagine", "fictional", "art", "narrative"]
        emotional_keywords = EMOTIONAL_KEYWORDS or ["feel", "emotion", "mood", "anxious", "happy", "sad", "stress", "worried", "excited"]
        strategy_keywords = STRATEGY_KEYWORDS or ["strategy", "plan", "decision", "approach", "compare", "analyze", "optimize", "best way"]
        logic_keywords = LOGIC_KEYWORDS or ["calculate", "solve", "compute", "+", "-", "*", "/", "explain", "how does"]
        
        creative_count = sum(1 for k in creative_keywords if k in ql)
        emotional_count = sum(1 for k in emotional_keywords if k in ql)
        strategy_count = sum(1 for k in strategy_keywords if k in ql)
        logic_count = sum(1 for k in logic_keywords if k in ql)
        
        # Add counts (4)
        features.extend([float(creative_count), float(emotional_count), float(strategy_count), float(logic_count)])
        
        # Add explicit agent-type hint flags (4)
        features.extend([
            1.0 if creative_count > 0 else 0.0,
            1.0 if emotional_count > 0 else 0.0,
            1.0 if strategy_count > 0 else 0.0,
            1.0 if logic_count > 0 else 0.0,
        ])
        
        # Mode encoding (one-hot-like)
        mode_map = {"concise": 0.0, "deep": 0.5, "planner": 1.0}
        features.append(mode_map.get(mode, 0.0))
        
        # Intent embedding (simplified: hash-based for now)
        # In production, use actual QCP/LLM embeddings
        intent_embedding = self._generate_intent_embedding(query)
        features.extend(intent_embedding)
        
        return features
    
    def _generate_intent_embedding(self, query: str) -> List[float]:
        """Generate intent embedding vector (128-d by default)"""
        # Simplified hash-based embedding
        # In production, use actual embedding model (sentence-transformers, QCP output, etc.)
        query_hash = hashlib.md5(query.lower().encode()).hexdigest()
        
        embedding = []
        for i in range(0, len(query_hash), 2):
            if len(embedding) >= self.intent_embedding_dim:
                break
            hex_pair = query_hash[i:i+2]
            val = int(hex_pair, 16) / 255.0  # Normalize to 0-1
            embedding.append(val)
        
        # Pad to target dimension
        while len(embedding) < self.intent_embedding_dim:
            embedding.append(0.0)
        
        return embedding[:self.intent_embedding_dim]
    
    def _extract_memory_features(self, context: Dict[str, Any]) -> List[float]:
        """Extract memory-related features"""
        features = []
        
        # Memory hits
        hits = context.get("_internal_hits", [])
        features.append(len(hits))  # Count
        
        if hits:
            scores = [hit.get("score", 0.0) for hit in hits]
            features.append(np.mean(scores))  # Avg relevance
            features.append(np.max(scores))   # Max relevance
        else:
            features.extend([0.0, 0.0])
        
        # Snapshot hash age (if available)
        snapshot_hash = context.get("memory_snapshot_hash", "")
        # Age estimation: assume recent if hash exists, old if missing
        # In production, store timestamp with hash
        features.append(1.0 if snapshot_hash else 0.0)
        
        return features
    
    def _extract_apt_features(self, apt_stats: Dict[str, Any]) -> List[float]:
        """Extract APT (Agent Performance Tracking) features"""
        features = []
        
        # Top-K agents' EMA stats (K=6)
        # For now, use placeholder values - in production fetch from APT system
        top_k = apt_stats.get("top_agents", [])
        
        for i in range(6):
            if i < len(top_k):
                agent = top_k[i]
                features.append(agent.get("ema_accuracy", 0.5))
                features.append(agent.get("ema_latency", 500.0) / 1000.0)  # Normalize to seconds
                features.append(agent.get("ema_confidence", 0.5))
            else:
                features.extend([0.0, 0.0, 0.0])
        
        # Agent diversity metric (number of unique specializations)
        diversity = len(set(a.get("specialization", "unknown") for a in top_k))
        features.append(diversity / 10.0)  # Normalize
        
        return features
    
    def _extract_system_features(self, 
                                 available_budget: Dict[str, Any],
                                 system_load: Optional[float]) -> List[float]:
        """Extract system resource features"""
        features = []
        
        # Available budget (tokens)
        token_budget = available_budget.get("tokens", 10000)
        features.append(token_budget / 100000.0)  # Normalize (100k max)
        
        # Latency budget (ms)
        latency_budget = available_budget.get("latency_ms", 60000)
        features.append(latency_budget / 300000.0)  # Normalize (5 min max)
        
        # System load
        features.append(system_load if system_load is not None else 0.0)
        
        return features
    
    def _extract_meta_features(self,
                               previous_coherence: Optional[float],
                               previous_repair_count: Optional[int],
                               user_preferences: Dict[str, Any]) -> List[float]:
        """Extract meta-state features"""
        features = []
        
        # Previous iteration coherence
        features.append(previous_coherence if previous_coherence is not None else 0.0)
        
        # Previous repair count
        features.append(float(previous_repair_count if previous_repair_count is not None else 0))
        
        # User preference flags
        features.append(1.0 if user_preferences.get("privacy_mode", False) else 0.0)
        features.append(1.0 if user_preferences.get("allow_memory_write", False) else 0.0)
        
        return features
    
    def _extract_safety_features(self,
                                 safety_flags: Dict[str, bool],
                                 query: str) -> List[float]:
        """Extract safety-related features"""
        features = []
        
        # Safety flags
        features.append(1.0 if safety_flags.get("contains_sensitive_keywords", False) else 0.0)
        features.append(1.0 if safety_flags.get("flagged_by_safety_precheck", False) else 0.0)
        
        # PII detection (simple check)
        pii_patterns = [
            r'\b\d{3}-\d{2}-\d{4}\b',  # SSN
            r'\b\d{10,}\b',  # Phone
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'  # Email
        ]
        has_pii = any(re.search(pattern, query) for pattern in pii_patterns)
        features.append(1.0 if has_pii else 0.0)
        
        return features
    
    def get_feature_dim(self) -> int:
        """Get the dimension of the feature vector"""
        # Query: 7 basic + 8 agent-type features + intent_embedding_dim (128)
        #   - len(query), len(words), question_words, imperative, pronouns, has_math, mode = 7
        #   - agent-type features = 8 (4 keyword counts + 4 hint flags)
        #   - intent_embedding = 128
        # Memory: 4 (count, avg_score, max_score, snapshot_hash)
        # APT: 19 (6 agents * 3 stats + diversity)
        # System: 3 (token_budget, latency_budget, system_load)
        # Meta: 4 (previous_coherence, previous_repair_count, privacy_mode, allow_memory_write)
        # CCV: 4 (mean_sim, last_gap, drift_rate, buffer_fill)
        # Safety: 3 (contains_sensitive_keywords, flagged_by_safety_precheck, has_pii)
        # Total: 7 + 8 + 128 + 4 + 19 + 3 + 4 + 4 + 3 = 180
        return 7 + 8 + self.intent_embedding_dim + 4 + 19 + 3 + 4 + 4 + 3

