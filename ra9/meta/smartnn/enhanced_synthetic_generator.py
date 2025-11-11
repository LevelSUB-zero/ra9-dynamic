"""
Enhanced Synthetic Generator with Real Pipeline State Diversity

Generates examples that better represent what SNN sees in production:
- Varied memory contexts (0-50+ hits, mixed confidence)
- Real APT performance patterns
- System load variations
- Budget constraints
- Multi-turn context
- Optimal action generation based on state
"""

import random
import time
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from .synthetic_advanced import (
    SyntheticExample, EpisodicItem, SemanticFact, 
    QueryComplexity, AdvancedSyntheticGenerator
)
from .state_encoder import StateEncoder
from .action_schema import Action, ActionEncoder


class EnhancedSyntheticGenerator(AdvancedSyntheticGenerator):
    """
    Enhanced generator with realistic state diversity
    
    Key improvements:
    - Varied memory contexts (0-50+ hits, mixed confidence)
    - Realistic APT performance patterns
    - System load variations
    - Budget constraints
    - REALISTIC approval rates (not 100%)
    - Varied correctness scores (0.3-0.95)
    - State-optimal action generation
    """
    
    def __init__(self, agent_vocab: Optional[List[str]] = None, 
                 match_real_patterns: bool = True,
                 freeform_corpus_path: Optional[str] = None,
                 open_random_ratio: float = 0.15,
                 open_random_noise: float = 0.2,
                 min_agents: Optional[int] = None,
                 min_depth: Optional[int] = None):
        """
        Args:
            agent_vocab: Agent vocabulary
            match_real_patterns: If True, match real data patterns (low approval, varied correctness)
        """
        super().__init__(agent_vocab, freeform_corpus_path=freeform_corpus_path)
        self.state_encoder = StateEncoder()
        self.match_real_patterns = match_real_patterns
        self.open_random_ratio = max(0.0, min(1.0, open_random_ratio))
        self.open_random_noise = max(0.0, min(1.0, open_random_noise))
        self.min_agents = max(1, int(min_agents)) if min_agents else None
        self.min_depth = max(1, int(min_depth)) if min_depth else None
        
        # Real data patterns (from analysis)
        self.real_approval_rate = 0.04  # 4% approved in real data
        self.real_avg_correctness = 0.65
        self.real_avg_reward = 0.31
    
    def generate_diverse_state_context(self, 
                                     query: str,
                                     family_id: str,
                                     complexity: QueryComplexity) -> Dict[str, Any]:
        """
        Generate realistic, diverse state context
        
        Mimics what SNN sees in production:
        - Varied memory hit counts
        - Mixed confidence levels
        - APT stats (agent performance history)
        - System load variations
        - Budget constraints
        """
        # Memory hits: 0-50+ hits with varying confidence
        memory_hit_count = random.choice([
            0, 0, 0,  # 30% no memory (new users, empty queries)
            *range(1, 5),  # 40% few hits
            *range(5, 15),  # 20% moderate
            *range(15, 30),  # 8% many hits
            *range(30, 51),  # 2% very many hits
        ])
        
        hits = []
        for i in range(memory_hit_count):
            hits.append({
                "id": f"hit_{i}",
                "content": f"memory_fact_{i}",
                "score": random.uniform(0.3, 0.99),  # Varying relevance
                "confidence": random.uniform(0.5, 0.95),  # Varying confidence
                "age_days": random.randint(0, 365),  # Staleness
                "source": random.choice(["episodic", "semantic", "working"])
            })
        
        # APT stats: Real agent performance patterns
        apt_stats = {"top_agents": []}
        for agent_id in self.agent_vocab:
            # Realistic performance patterns
            ema_accuracy = random.uniform(0.6, 0.95)
            ema_latency = random.uniform(200, 2000)  # ms
            ema_confidence = random.uniform(0.65, 0.92)
            
            # Some agents better for certain query types
            if "logic" in agent_id and "explain" in query.lower():
                ema_accuracy += 0.1
            elif "creative" in agent_id and "write" in query.lower():
                ema_accuracy += 0.1
            
            apt_stats["top_agents"].append({
                "specialization": agent_id.split("_")[0],
                "agent_id": agent_id,
                "ema_accuracy": ema_accuracy,
                "ema_latency": ema_latency,
                "ema_confidence": ema_confidence,
                "success_count": random.randint(50, 1000),
                "total_count": random.randint(100, 1200)
            })
        
        # System load: Vary based on time of day pattern
        system_load = random.choice([
            0.1, 0.1, 0.2,  # Low load (30%)
            0.3, 0.4, 0.5, 0.6,  # Medium load (40%)
            0.7, 0.8, 0.9,  # High load (30%)
        ])
        
        # Budget constraints: Vary based on complexity
        if complexity == QueryComplexity.EASY:
            tokens = random.choice([500, 1000, 2000])
            latency_ms = random.choice([1000, 2000, 3000])
        elif complexity == QueryComplexity.MEDIUM:
            tokens = random.choice([2000, 5000, 8000])
            latency_ms = random.choice([3000, 5000, 8000])
        else:  # HARD
            tokens = random.choice([5000, 10000, 15000])
            latency_ms = random.choice([8000, 12000, 20000])
        
        return {
            "_internal_hits": hits,
            "memory_snapshot_hash": f"hash_{int(time.time())}",
            "apt_stats": apt_stats,
            "available_budget": {
                "tokens": tokens,
                "latency_ms": latency_ms
            },
            "system_load": system_load,
            "user_preferences": {
                "mode_preference": random.choice(["concise", "deep", "planner"]),
                "speed_vs_quality": random.uniform(0.0, 1.0)
            }
        }
    
    def generate_optimal_action(self,
                               query: str,
                               context: Dict[str, Any],
                               complexity: QueryComplexity) -> Action:
        """
        Generate OPTIMAL action based on state (not template-based)
        
        This is what SNN should learn to predict.
        """
        memory_hits = context.get("_internal_hits", [])
        apt_stats = context.get("apt_stats", {}).get("top_agents", [])
        budget = context.get("available_budget", {})
        system_load = context.get("system_load", 0.5)
        
        # Map query to appropriate agent based on content
        query_lower = query.lower()
        
        # Determine primary agent based on query type
        if any(word in query_lower for word in ["math", "calculate", "compute", "+", "-", "*", "/", "what is", "2+2", "solve"]):
            primary_agent = "logic_v1"
        elif any(word in query_lower for word in ["story", "write", "poem", "creative", "imagine", "create a"]):
            primary_agent = "creative_v1"
        elif any(word in query_lower for word in ["feel", "emotion", "mood", "happy", "sad", "anxious"]):
            primary_agent = "emotion_v1"
        elif any(word in query_lower for word in ["analyze", "strategy", "plan", "decision", "pros and cons", "compare"]):
            primary_agent = "strategy_v1"
        elif any(word in query_lower for word in ["remember", "recall", "what did", "what was", "name", "like", "favorite"]):
            # Memory/recall queries should use logic
            primary_agent = "logic_v1"
        else:
            # Default: use best agent from APT stats
            primary_agent = max(apt_stats, key=lambda a: a["ema_accuracy"])["agent_id"]
        
        # Optimal agent selection based on query type + complexity
        selected_agents = []
        
        # Simple query: single appropriate agent
        if complexity == QueryComplexity.EASY and len(query.split()) < 10:
            selected_agents = [primary_agent]
            depth_budget = 1
            require_council = False
            do_memory_fetch = len(memory_hits) > 0
        
        # Medium: primary agent + 1 complementary agent
        elif complexity == QueryComplexity.MEDIUM:
            # Add complementary agent based on primary
            complementary_map = {
                "logic_v1": ["creative_v1", "strategy_v1"],
                "creative_v1": ["emotion_v1", "logic_v1"],
                "emotion_v1": ["creative_v1", "logic_v1"],
                "strategy_v1": ["logic_v1", "creative_v1"]
            }
            complementary_options = complementary_map.get(primary_agent, ["logic_v1"])
            selected_agents = [primary_agent, random.choice(complementary_options)]
            depth_budget = random.randint(1, 2)
            require_council = True
            do_memory_fetch = len(memory_hits) > 2
        
        # Hard: primary + 2-3 agents based on system load
        else:
            selected_agents = [primary_agent]
            # Add other agents based on APT performance and system load
            other_agents = [a["agent_id"] for a in apt_stats if a["agent_id"] != primary_agent]
            sorted_others = sorted(other_agents, key=lambda aid: 
                next((a["ema_accuracy"] for a in apt_stats if a["agent_id"] == aid), 0.5), reverse=True)
            
            if system_load < 0.5:  # Low load: add 2 more agents
                selected_agents.extend(sorted_others[:2])
            else:  # High load: add 1 more agent
                selected_agents.extend(sorted_others[:1])
            
            depth_budget = random.randint(2, 4)
            require_council = True
            do_memory_fetch = True

        # Enforce minimum number of agents if requested
        if self.min_agents and len(selected_agents) < self.min_agents:
            # Fill with top-performing remaining agents
            remaining = [a["agent_id"] for a in apt_stats if a["agent_id"] not in selected_agents]
            remaining_sorted = sorted(remaining, key=lambda aid:
                next((a["ema_accuracy"] for a in apt_stats if a["agent_id"] == aid), 0.5), reverse=True)
            need = max(0, self.min_agents - len(selected_agents))
            selected_agents.extend(remaining_sorted[:need])

        # Enforce minimum depth if requested
        if self.min_depth:
            depth_budget = max(depth_budget, self.min_depth)
        
        # Time budgets based on APT latency + complexity
        time_budgets = {}
        for agent_id in selected_agents:
            agent_stats = next((a for a in apt_stats if a["agent_id"] == agent_id), None)
            if agent_stats:
                base_latency = agent_stats["ema_latency"]
                # Add buffer based on complexity
                buffer = {QueryComplexity.EASY: 1.2, QueryComplexity.MEDIUM: 1.5, QueryComplexity.HARD: 2.0}
                time_budgets[agent_id] = int(base_latency * buffer.get(complexity, 1.5))
            else:
                time_budgets[agent_id] = 3000
        
        # Early exit: More aggressive for simple queries or low budget
        early_exit_bias = 0.0
        if complexity == QueryComplexity.EASY:
            early_exit_bias = -0.2  # Exit early
        elif budget.get("latency_ms", 10000) < 5000:
            early_exit_bias = -0.1  # Time pressure
        else:
            early_exit_bias = 0.1  # Take time for quality
        
        return Action(
            agent_list=selected_agents,
            depth_budget=depth_budget,
            time_budgets=time_budgets,
            early_exit_threshold_bias=early_exit_bias,
            do_memory_fetch=do_memory_fetch,
            require_council=require_council,
            exploration_noise=0.0
        )
    
    def generate_enhanced_example(self,
                                  family_id: str,
                                  complexity: QueryComplexity = QueryComplexity.EASY,
                                  seed: Optional[int] = None) -> SyntheticExample:
        """Generate example with realistic state diversity"""
        if seed:
            random.seed(seed)
            np.random.seed(seed)
        
        # Generate base example
        base_example = super().generate_example(family_id, complexity, seed)
        
        # Generate realistic state context
        context = self.generate_diverse_state_context(
            base_example.query,
            family_id,
            complexity
        )
        
        # Generate OPTIMAL action (what SNN should learn)
        optimal_action = self.generate_optimal_action(
            base_example.query,
            context,
            complexity
        )
        
        # Update example with optimal action
        base_example.expected_action = optimal_action
        
        # Update metadata with state info
        if not hasattr(base_example, 'context_state'):
            base_example.context_state = context
        
        return base_example
    
    def generate_curriculum_dataset(self,
                                   easy_count: int = 300,
                                   medium_count: int = 350,
                                   hard_count: int = 200,
                                   adversarial_count: int = 100,
                                   edge_count: int = 50,
                                   base_seed: int = 42) -> List[SyntheticExample]:
        """Generate enhanced curriculum dataset"""
        examples = []
        example_counter = 0
        
        # Collect all templates
        all_templates = []
        for family_id, family_data in self.families.items():
            for complexity_name, templates in family_data.items():
                if isinstance(templates, list):
                    for template in templates:
                        all_templates.append((family_id, complexity_name, template))
        
        # Generate with enhanced state
        for complexity, count in [
            (QueryComplexity.EASY, easy_count),
            (QueryComplexity.MEDIUM, medium_count),
            (QueryComplexity.HARD, hard_count)
        ]:
            templates = [t for t in all_templates if t[1] == complexity.value]
            for i in range(count):
                template_info = templates[i % len(templates)] if templates else (list(self.families.keys())[0], "easy", "")
                seed = base_seed + example_counter * 1000 + hash(template_info[2]) % 10000
                
                example = self.generate_enhanced_example(template_info[0], complexity, seed)
                examples.append(example)
                example_counter += 1
        
        # Add adversarial and edge (use base generator)
        adv_examples = self._generate_adversarial_examples(adversarial_count)
        edge_examples = self._generate_edge_cases(edge_count)
        examples.extend(adv_examples)
        examples.extend(edge_examples)
        
        return examples

    def generate_balanced_dataset_by_agent_type(self,
                                                total_count: int,
                                                agent_type_distribution: Optional[Dict[str, float]] = None,
                                                base_seed: int = 42) -> List[SyntheticExample]:
        """Generate dataset balanced by agent type with internal easy/medium/hard split.

        Splits total_count across agent types (logic, creative, emotion, strategy)
        according to agent_type_distribution (defaults to equal 0.25 each). Within
        each agent type, distribute by complexity: 40% easy, 35% medium, 25% hard.
        Adversarial/edge are not included here; add separately if needed.
        """
        dist = agent_type_distribution or {
            "logic": 0.25,
            "creative": 0.25,
            "emotion": 0.25,
            "strategy": 0.25,
        }
        # Normalize just in case
        total_weight = sum(dist.values()) or 1.0
        dist = {k: v / total_weight for k, v in dist.items()}

        # Map agent types to template families
        agent_type_to_families = {
            "logic": ["logical_analysis", "multi_step_reasoning", "memory_confirm_simple", "memory_write"],
            "creative": ["creative_task", "open_domain_random"],
            "emotion": ["emotional_support", "open_domain_random"],
            "strategy": ["strategic_planning", "open_domain_random"],
        }

        # Complexity split
        def split_counts(n: int) -> Dict[QueryComplexity, int]:
            easy = int(round(n * 0.40))
            medium = int(round(n * 0.35))
            hard = max(0, n - easy - medium)
            return {
                QueryComplexity.EASY: easy,
                QueryComplexity.MEDIUM: medium,
                QueryComplexity.HARD: hard,
            }

        examples: List[SyntheticExample] = []
        example_counter = 0

        for agent_type, weight in dist.items():
            count_for_type = int(round(total_count * weight))
            if count_for_type <= 0:
                continue

            families = agent_type_to_families.get(agent_type, list(self.families.keys()))
            # Build template pools per complexity for selected families
            easy_pool = []
            medium_pool = []
            hard_pool = []
            for fid in families + ["open_domain_random"]:
                fam = self.families.get(fid, {})
                if isinstance(fam.get("easy"), list):
                    for t in fam.get("easy", []):
                        easy_pool.append((fid, QueryComplexity.EASY, t))
                if isinstance(fam.get("medium"), list):
                    for t in fam.get("medium", []):
                        medium_pool.append((fid, QueryComplexity.MEDIUM, t))
                if isinstance(fam.get("hard"), list):
                    for t in fam.get("hard", []):
                        hard_pool.append((fid, QueryComplexity.HARD, t))

            pools = {
                QueryComplexity.EASY: easy_pool if easy_pool else [(families[0], QueryComplexity.EASY, "")],
                QueryComplexity.MEDIUM: medium_pool if medium_pool else [(families[0], QueryComplexity.MEDIUM, "")],
                QueryComplexity.HARD: hard_pool if hard_pool else [(families[0], QueryComplexity.HARD, "")],
            }

            counts = split_counts(count_for_type)
            for complexity, n in counts.items():
                pool = pools[complexity]
                for i in range(n):
                    # With some probability, switch to open-domain generation
                    if random.random() < self.open_random_ratio:
                        family_id, template = "open_domain_random", "{freeform}"
                    else:
                        family_id, _, template = pool[i % len(pool)]
                    seed = base_seed + example_counter * 1000 + hash((family_id, template, complexity.value)) % 10000
                    ex = self.generate_enhanced_example(family_id, complexity, seed)
                    examples.append(ex)
                    example_counter += 1

        return examples
    
    def _simulate_error_scenarios(self, query: str, context: Dict[str, Any], complexity: QueryComplexity) -> Dict[str, Any]:
        """
        Simulate realistic error scenarios that SNN needs to learn from
        
        Returns error flags and reasons:
        - memory_read_failed: Permission denied, empty memory, stale data
        - memory_write_rejected: Low confidence, security flags, consent denied
        - agent_failure: Timeout, error, low quality output
        - tool_unavailable: Offline, rate limited, permission denied
        - council_rejection: Low scores, conflicting evidence, safety flags
        """
        import random
        
        errors = {
            "memory_read_failed": False,
            "memory_write_rejected": False,
            "agent_failure": False,
            "tool_unavailable": False,
            "council_rejection": False,
            "error_reason": None
        }
        
        # Determine if this should be an error scenario (10-20% of examples)
        is_error_scenario = random.random() < {
            QueryComplexity.EASY: 0.10,      # 10% errors for easy
            QueryComplexity.MEDIUM: 0.15,    # 15% errors for medium
            QueryComplexity.HARD: 0.25,      # 25% errors for hard
            QueryComplexity.ADVERSARIAL: 0.40, # 40% errors for adversarial
            QueryComplexity.EDGE: 0.50       # 50% errors for edge cases
        }.get(complexity, 0.15)
        
        if not is_error_scenario:
            return errors
        
        # Choose error type based on query and context
        error_type = random.choices(
            ["memory_read", "memory_write", "agent", "tool", "council"],
            weights=[0.25, 0.20, 0.25, 0.15, 0.15]  # Distribution of error types
        )[0]
        
        # Memory read failures
        if error_type == "memory_read":
            errors["memory_read_failed"] = True
            errors["error_reason"] = random.choice([
                "permission_denied",      # User doesn't have permission
                "empty_memory",           # No data found
                "stale_data",            # Data too old
                "privacy_violation",      # Privacy flags set
                "consent_required"        # Need explicit consent
            ])
        
        # Memory write rejections
        elif error_type == "memory_write":
            errors["memory_write_rejected"] = True
            errors["error_reason"] = random.choice([
                "low_confidence",         # Write confidence too low
                "security_flag",          # Security check failed
                "consent_denied",         # User denied consent
                "duplicate_content",      # Already exists
                "malformed_data"         # Data format invalid
            ])
        
        # Agent failures
        elif error_type == "agent":
            errors["agent_failure"] = True
            errors["error_reason"] = random.choice([
                "timeout",                # Agent timed out
                "low_quality",            # Output quality too low
                "internal_error",         # Agent crashed
                "resource_exhausted",     # Out of memory/tokens
                "invalid_response"        # Malformed output
            ])
        
        # Tool unavailable
        elif error_type == "tool":
            errors["tool_unavailable"] = True
            errors["error_reason"] = random.choice([
                "offline",                # Tool is down
                "rate_limited",           # Too many requests
                "permission_denied",      # No tool access
                "invalid_credentials",    # Auth failed
                "quota_exceeded"          # Usage limit reached
            ])
        
        # Council rejection
        elif error_type == "council":
            errors["council_rejection"] = True
            errors["error_reason"] = random.choice([
                "low_scores",             # All scores below threshold
                "conflicting_evidence",   # Evidence contradicts
                "safety_flag",            # Safety check failed
                "privacy_violation",      # Privacy concerns
                "incoherent_response"     # Response doesn't make sense
            ])
        
        return errors
    
    def _simulate_realistic_decision(self, 
                                    agent_outputs: List,
                                    council_votes: List,
                                    complexity: QueryComplexity,
                                    context: Dict[str, Any],
                                    error_flags: Optional[Dict[str, Any]] = None) -> tuple:
        """
        Simulate realistic decision matching real data patterns
        
        Includes error scenarios:
        - Memory read failures (permission denied, empty, stale)
        - Memory write rejections (low confidence, security, consent)
        - Agent failures (timeout, error, low quality)
        - Tool unavailability (offline, rate limited)
        - Council rejections (low scores, conflicts, safety)
        
        Returns: (winner, score, approved, repair_iterations)
        """
        import random
        
        error_flags = error_flags or {}
        
        # If error scenario, force rejection
        if error_flags.get("memory_read_failed") or error_flags.get("memory_write_rejected"):
            return None, 0.0, False, 0
        
        if not agent_outputs or error_flags.get("agent_failure"):
            return None, 0.0, False, 0
        
        if error_flags.get("tool_unavailable"):
            # Can still proceed but with reduced quality
            pass
        
        # Calculate base score
        candidate_scores = {}
        for vote in council_votes:
            if vote.candidate_id not in candidate_scores:
                candidate_scores[vote.candidate_id] = []
            avg_score = sum(vote.scores.values()) / len(vote.scores)
            candidate_scores[vote.candidate_id].append(avg_score)
        
        if not candidate_scores:
            return None, 0.0, False, 0
        
        best_candidate = max(candidate_scores.keys(), key=lambda k: np.mean(candidate_scores[k]))
        base_score = np.mean(candidate_scores[best_candidate])
        
        # Council rejection overrides
        if error_flags.get("council_rejection"):
            base_score = random.uniform(0.2, 0.5)  # Low score due to rejection
        
        # REALISTIC approval rate (matching real data: ~4% approved)
        if self.match_real_patterns:
            # More realistic: only high-quality outputs get approved
            approval_probability = {
                QueryComplexity.EASY: 0.15,  # 15% for easy
                QueryComplexity.MEDIUM: 0.08,  # 8% for medium
                QueryComplexity.HARD: 0.03,  # 3% for hard
                QueryComplexity.ADVERSARIAL: 0.01,  # 1% for adversarial
                QueryComplexity.EDGE: 0.02  # 2% for edge
            }
            
            # Error scenarios reduce approval chance
            if error_flags.get("council_rejection") or error_flags.get("tool_unavailable"):
                approval_probability = {k: v * 0.3 for k, v in approval_probability.items()}
            
            # Higher score = better chance, but still low
            approval_threshold = 0.85 + (complexity.value == "hard") * 0.1
            approved = base_score >= approval_threshold and random.random() < approval_probability.get(complexity, 0.05)
        else:
            # Legacy: higher threshold for harder
            approval_threshold = 0.7 if complexity == QueryComplexity.EASY else 0.8
            approved = base_score >= approval_threshold
        
        # REALISTIC correctness scores (varied, not always 1.0)
        if self.match_real_patterns:
            if approved:
                # Approved examples: high but varied (0.7-0.95)
                correctness = random.uniform(0.7, 0.95)
            else:
                # Rejected examples: varied (0.3-0.7), lower for errors
                if error_flags.get("memory_read_failed") or error_flags.get("memory_write_rejected"):
                    correctness = random.uniform(0.2, 0.5)  # Memory errors = low correctness
                elif error_flags.get("agent_failure") or error_flags.get("tool_unavailable"):
                    correctness = random.uniform(0.3, 0.6)  # Agent/tool errors = medium correctness
                else:
                    correctness = random.uniform(0.3, 0.7)  # Normal rejection
        else:
            correctness = 1.0 if approved else 0.5
        
        # Repair iterations (realistic: 0-3, higher for hard and errors)
        repair_iterations = 0
        if not approved:
            if error_flags.get("memory_read_failed") or error_flags.get("memory_write_rejected"):
                # Memory errors usually don't repair (need different approach)
                repair_iterations = random.choices([0, 1], weights=[0.8, 0.2])[0]
            elif error_flags.get("agent_failure") or error_flags.get("tool_unavailable"):
                # Agent/tool errors might retry
                repair_iterations = random.choices([0, 1, 2], weights=[0.5, 0.3, 0.2])[0]
            elif complexity in [QueryComplexity.HARD, QueryComplexity.ADVERSARIAL]:
                repair_iterations = random.choices(
                    [0, 1, 2, 3],
                    weights=[0.6, 0.25, 0.1, 0.05]
                )[0]
        
        # Final score affected by correctness and approval
        final_score = base_score * correctness
        
        return best_candidate, final_score, approved, repair_iterations
    
    def generate_enhanced_example(self,
                                  family_id: str,
                                  complexity: QueryComplexity = QueryComplexity.EASY,
                                  seed: Optional[int] = None) -> SyntheticExample:
        """Generate example with realistic state diversity and outcomes"""
        if seed:
            random.seed(seed)
            np.random.seed(seed)
        
        # Generate base example
        base_example = super().generate_example(family_id, complexity, seed)
        
        # Generate realistic state context
        context = self.generate_diverse_state_context(
            base_example.query,
            family_id,
            complexity
        )
        
        # Simulate error scenarios (memory read failures, write rejections, etc.)
        error_flags = self._simulate_error_scenarios(
            base_example.query,
            context,
            complexity
        )
        
        # Generate OPTIMAL action (what SNN should learn)
        # Adjust action based on error scenarios
        optimal_action = self.generate_optimal_action(
            base_example.query,
            context,
            complexity
        )
        
        # If memory read failed, don't fetch memory
        if error_flags.get("memory_read_failed"):
            optimal_action.do_memory_fetch = False
        
        # If memory write rejected, indicate in action
        if error_flags.get("memory_write_rejected"):
            optimal_action.require_council = True  # Always council for rejected writes
        
        # REALISTIC decision simulation (matching real patterns)
        # Include error scenarios
        winner, final_score, approved, repair_iterations = self._simulate_realistic_decision(
            base_example.agent_outputs if hasattr(base_example, 'agent_outputs') else [],
            base_example.council_votes if hasattr(base_example, 'council_votes') else [],
            complexity,
            context,
            error_flags
        )
        
        # Update example
        base_example.expected_action = optimal_action
        base_example.approved = approved
        base_example.final_score = final_score
        base_example.repair_iterations = repair_iterations
        
        # Store error flags for training
        base_example.error_flags = error_flags
        
        # Update metadata
        if not hasattr(base_example, 'context_state'):
            base_example.context_state = context
        
        return base_example
    
    def to_training_dict_enhanced(self, example: SyntheticExample) -> Dict[str, Any]:
        """Convert to training format with realistic rewards"""
        from .action_schema import ActionEncoder
        
        action_encoder = ActionEncoder(agent_vocab=self.agent_vocab)
        
        # Build context from example's context_state if available
        if hasattr(example, 'context_state'):
            context = example.context_state
        else:
            # Fallback: build from semantic facts
            context = {
                "_internal_hits": [
                    {
                        "id": f.fact_id,
                        "content": f"{f.canonical_key}={f.value}",
                        "score": f.confidence
                    }
                    for f in example.semantic_facts
                ],
                "memory_snapshot_hash": f"hash_{example.example_id}",
                "apt_stats": {
                    "top_agents": [
                        {
                            "specialization": agent_id.split("_")[0],
                            "agent_id": agent_id,
                            "ema_accuracy": random.uniform(0.7, 0.95),
                            "ema_latency": random.uniform(300, 800),
                            "ema_confidence": random.uniform(0.7, 0.9)
                        }
                        for agent_id in self.agent_vocab[:3]
                    ]
                },
                "available_budget": {
                    "tokens": 10000,
                    "latency_ms": 60000
                }
            }
        
        # Encode state
        state_vector = self.state_encoder.encode(
            query=example.query,
            context=context,
            mode="concise" if example.complexity == QueryComplexity.EASY else "deep",
            user_id="synthetic_user"
        )
        
        # Encode action
        action_vector = None
        if example.expected_action:
            action_vector = action_encoder.encode(example.expected_action).tolist()
        
        # REALISTIC reward (matching real data patterns)
        # Ensure approved is a boolean
        approved = bool(getattr(example, 'approved', False))
        
        if self.match_real_patterns:
            # Varied correctness (not always 1.0)
            if approved:
                correctness = random.uniform(0.7, 0.95)
            else:
                correctness = random.uniform(0.3, 0.7)
            
            # Realistic latency/cost penalties
            latency_penalty = random.uniform(0.2, 0.6) if example.approved else random.uniform(0.4, 0.8)
            cost_penalty = random.uniform(0.1, 0.5)
            
            # Total reward: lower for rejected, higher for approved
            if example.approved:
                total_reward = random.uniform(0.5, 0.8)
            else:
                total_reward = random.uniform(0.1, 0.4)
        else:
            # Legacy: always high
            correctness = 1.0
            latency_penalty = random.uniform(0.2, 0.4)
            cost_penalty = random.uniform(0.2, 0.4)
            total_reward = 0.8
        
        reward = {
            "correctness_score": correctness,
            "raw_correctness": correctness,
            "coherence_score": random.uniform(0.7, 0.95) if example.approved else random.uniform(0.4, 0.7),
            "final_score": example.final_score,
            "repair_penalty": 0.0 if example.repair_iterations == 0 else 0.1 * example.repair_iterations,
            "quick_eval_penalty": 0.0,
            "latency_penalty": latency_penalty,
            "token_cost_penalty": cost_penalty,
            "safety_penalty": 0.0,
            "privacy_penalty": 0.0,
            "total_reward": total_reward,
            "approved": approved,
            "speculative": False
        }
        
        return {
            "state": state_vector.tolist(),
            "action": action_vector,
            "reward": reward,
            "metadata": {
                "event_id": example.example_id,
                "job_id": f"job_{example.example_id}",
                "timestamp": int(time.time()),
                "query": example.query,
                "synthetic": True,
                "complexity": example.complexity.value,
                "template_id": example.template_id,
                "variant_id": example.variant_id,
                "ground_truth": {
                    "expected_memory_used": example.expected_memory_used,
                    "expected_agents": example.expected_agents,
                    "repair_expected": example.repair_expected,
                    "explanation": example.ground_truth_explanation
                },
                "error_flags": getattr(example, 'error_flags', {}),
                "error_reason": getattr(example, 'error_flags', {}).get("error_reason") if hasattr(example, 'error_flags') else None
            }
        }
    
    def export_to_training_format(self, examples: List[SyntheticExample], output_file: str):
        """Export examples to SNN training format with realistic patterns"""
        import json
        
        training_examples = []
        
        for example in examples:
            training_dict = self.to_training_dict_enhanced(example)
            training_examples.append(training_dict)
        
        with open(output_file, 'w') as f:
            for ex in training_examples:
                f.write(json.dumps(ex) + '\n')
        
        print(f"✅ Exported {len(training_examples)} examples to {output_file}")
        
        # Print stats (matching real data patterns)
        approved = sum(1 for ex in training_examples if ex["reward"]["approved"])
        avg_correctness = sum(ex["reward"]["correctness_score"] for ex in training_examples) / len(training_examples)
        avg_reward = sum(ex["reward"]["total_reward"] for ex in training_examples) / len(training_examples)
        
        print(f"\n📊 Realistic Statistics:")
        print(f"  Approved: {approved}/{len(training_examples)} ({approved/len(training_examples)*100:.1f}%)")
        print(f"  Avg correctness: {avg_correctness:.2f}")
        print(f"  Avg reward: {avg_reward:.2f}")
        
        # Error scenarios
        error_counts = {
            "memory_read_failed": 0,
            "memory_write_rejected": 0,
            "agent_failure": 0,
            "tool_unavailable": 0,
            "council_rejection": 0
        }
        for ex in training_examples:
            error_flags = ex.get("metadata", {}).get("error_flags", {})
            for error_type in error_counts:
                if error_flags.get(error_type):
                    error_counts[error_type] += 1
        
        total_errors = sum(error_counts.values())
        if total_errors > 0:
            print(f"\n📊 Error Scenarios (for SNN to learn from failures):")
            print(f"  Total with errors: {total_errors}/{len(training_examples)} ({total_errors/len(training_examples)*100:.1f}%)")
            for error_type, count in error_counts.items():
                if count > 0:
                    print(f"    {error_type}: {count} ({count/total_errors*100:.1f}% of errors)")
        
        # Complexity distribution
        complexity_counts = {}
        for ex in training_examples:
            comp = ex["metadata"]["complexity"]
            complexity_counts[comp] = complexity_counts.get(comp, 0) + 1
        
        print(f"\n📊 Complexity distribution:")
        for comp, count in complexity_counts.items():
            print(f"  {comp}: {count} ({count/len(training_examples)*100:.1f}%)")

