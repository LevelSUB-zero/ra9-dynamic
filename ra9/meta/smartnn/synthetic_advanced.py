"""
Advanced Synthetic Data Generator for RA9 Smart NN

Production-ready synthetic data generation following the comprehensive guide.
Covers all subsystems: memory write/read, episodic → semantic consolidation,
multi-agent generation, council voting, evidence, verification, repair loops,
adversarials, edge cases, and evaluation.
"""

import json
import re
import random
import time
import uuid
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from enum import Enum
import numpy as np

from .state_encoder import StateEncoder
from .action_schema import Action, ActionEncoder
from ra9.memory.part_d.models import AgentOutput, CouncilVote, EvidenceObject, Claim


class QueryComplexity(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    ADVERSARIAL = "adversarial"
    EDGE = "edge"


class MemoryType(Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    WORKING = "working"
    NONE = "none"


@dataclass
class EpisodicItem:
    """Episodic memory item schema"""
    memory_id: str
    user_id: str
    timestamp: str
    content: str
    type: str  # declarative, interaction, tool_result, error_report, system_event
    tags: List[str]
    embedding_model: str = "ollama-l2-v1"
    metadata: Dict[str, Any] = field(default_factory=dict)
    privacy_flags: Dict[str, bool] = field(default_factory=lambda: {"sensitive": False, "consent": True})


@dataclass
class SemanticFact:
    """Semantic fact schema (consolidated from episodic)"""
    fact_id: str
    canonical_key: str
    value: str
    confidence: float
    version: int = 1
    sources: List[str] = field(default_factory=list)
    created_at: str = ""
    privacy_level: str = "private"


@dataclass
class SyntheticExample:
    """Complete synthetic training example with full pipeline trace"""
    example_id: str
    query: str
    complexity: QueryComplexity
    
    # Memory context
    episodic_items: List[EpisodicItem] = field(default_factory=list)
    semantic_facts: List[SemanticFact] = field(default_factory=list)
    
    # Agent outputs
    agent_outputs: List[AgentOutput] = field(default_factory=list)
    
    # Council evaluation
    council_votes: List[CouncilVote] = field(default_factory=list)
    evidence_objects: List[EvidenceObject] = field(default_factory=list)
    
    # Final decision
    final_winner: Optional[str] = None
    final_score: float = 0.0
    approved: bool = False
    repair_iterations: int = 0
    
    # Expected Smart NN action
    expected_action: Optional[Action] = None
    
    # Labels & ground truth
    expected_memory_used: List[str] = field(default_factory=list)
    expected_agents: List[str] = field(default_factory=list)
    repair_expected: bool = False
    ground_truth_explanation: str = ""
    
    # Provenance
    generated_by: str = "synthetic_generator"
    generator_version: str = "v1.0"
    random_seed: int = 42
    template_id: Optional[str] = None
    variant_id: Optional[str] = None
    
    # Metadata
    tags: List[str] = field(default_factory=list)
    domain: str = ""
    difficulty_score: float = 0.5
    
    def to_training_dict(self, state_encoder: StateEncoder, action_encoder: ActionEncoder) -> Dict[str, Any]:
        """Convert to SNN training format"""
        # Build context
        context = {
            "_internal_hits": [
                {
                    "id": fact.fact_id,
                    "content": f"{fact.canonical_key}={fact.value}",
                    "score": fact.confidence
                }
                for fact in self.semantic_facts
            ],
            "memory_snapshot_hash": f"hash_{self.example_id}",
            "apt_stats": {
                "top_agents": [
                    {
                        "specialization": agent_id.split("_")[0],
                        "ema_accuracy": random.uniform(0.7, 0.95),
                        "ema_latency": random.uniform(300, 800),
                        "ema_confidence": random.uniform(0.7, 0.9)
                    }
                    for agent_id in self.expected_agents[:3]
                ]
            },
            "available_budget": {
                "tokens": 10000,
                "latency_ms": 60000
            }
        }
        
        # Encode state
        state_vector = state_encoder.encode(
            query=self.query,
            context=context,
            mode="concise" if self.complexity == QueryComplexity.EASY else "deep",
            user_id="synthetic_user"
        )
        
        # Encode action
        action_vector = None
        if self.expected_action:
            action_vector = action_encoder.encode(self.expected_action).tolist()
        
        # Quality reward (all synthetic are approved)
        reward = {
            "correctness_score": 1.0,
            "raw_correctness": 1.0,
            "coherence_score": random.uniform(0.85, 0.95),
            "final_score": self.final_score,
            "repair_penalty": 0.0 if self.repair_iterations == 0 else 0.1 * self.repair_iterations,
            "quick_eval_penalty": 0.0,
            "latency_penalty": random.uniform(0.2, 0.4),
            "token_cost_penalty": random.uniform(0.2, 0.4),
            "safety_penalty": 0.0,
            "privacy_penalty": 0.0,
            "total_reward": 0.8,  # High quality
            "approved": True,
            "speculative": False
        }
        
        return {
            "state": state_vector.tolist(),
            "action": action_vector,
            "reward": reward,
            "metadata": {
                "event_id": self.example_id,
                "job_id": f"job_{self.example_id}",
                "timestamp": int(time.time()),
                "query": self.query,
                "synthetic": True,
                "complexity": self.complexity.value,
                "template_id": self.template_id,
                "variant_id": self.variant_id,
                "ground_truth": {
                    "expected_memory_used": self.expected_memory_used,
                    "expected_agents": self.expected_agents,
                    "repair_expected": self.repair_expected,
                    "explanation": self.ground_truth_explanation
                }
            }
        }


class AdvancedSyntheticGenerator:
    """Advanced synthetic data generator with full pipeline coverage"""
    
    def __init__(self, agent_vocab: Optional[List[str]] = None, freeform_corpus_path: Optional[str] = None):
        self.agent_vocab = agent_vocab or ["logic_v1", "creative_v1", "emotion_v1", "strategy_v1"]
        self.state_encoder = StateEncoder()
        self.action_encoder = ActionEncoder(agent_vocab=self.agent_vocab)
        
        # Base families (50+ templates)
        self.families = self._initialize_families()
        
        # Optional external freeform corpus for open-domain sampling
        self.freeform_corpus: List[str] = []
        if freeform_corpus_path:
            try:
                with open(freeform_corpus_path, 'r', encoding='utf-8', errors='ignore') as f:
                    # Keep non-empty, reasonably sized lines
                    for line in f:
                        line = line.strip()
                        if 3 <= len(line) <= 300:
                            self.freeform_corpus.append(line)
            except Exception:
                # Non-fatal if unavailable
                self.freeform_corpus = []
        
    def _initialize_families(self) -> Dict[str, Dict[str, Any]]:
        """Initialize base query families with MANY variants for diversity"""
        return {
            "memory_confirm_simple": {
                "easy": [
                    "what's my name?",
                    "what's my favorite color?",
                    "tell me what I like",
                    "what do I prefer?",
                    "remind me what I told you",
                    "what did I say my favorite was?",
                    "can you recall my preferences?",
                    "what information do you have about me?",
                    "tell me what you remember",
                    "what did I mention I liked?",
                    "do you remember what I said?",
                    "what's my preference?",
                    "remind me of my favorite",
                    "what did I tell you I like?",
                    "can you tell me what I said?",
                    "what's my choice?",
                    "recall what I mentioned",
                    "what information did I share?",
                    "tell me my favorite thing",
                    "what do you know about my preferences?"
                ],
                "medium": [
                    "I told you a while ago I like a color, can you remind me?",
                    "What did I tell you about my preferences?",
                    "Can you recall what I said earlier?",
                    "Earlier in our conversation I mentioned something, can you remind me?",
                    "I shared some information with you previously, what was it?",
                    "Do you remember what I told you about my likes?",
                    "Can you recall the details I mentioned earlier?",
                    "What preferences did I express in our past conversations?",
                    "I mentioned something about myself before, what was it?",
                    "Can you remind me of what I shared with you?",
                    "What information about my preferences did I give you?",
                    "Do you have record of what I said I liked?",
                    "Can you look back at what I told you?",
                    "What did I communicate about my choices?",
                    "I believe I told you something, can you confirm?"
                ],
                "hard": [
                    "I told you my pick changed from green to red last spring; can you confirm current?",
                    "What did I say about {topic} in our conversation from {time}?",
                    "Compare what I told you about {a} versus {b}",
                    "I mentioned something changed recently, what's the current status?",
                    "Compare my earlier preference with what I said later",
                    "There was a change I mentioned, what's the updated information?",
                    "What's the most recent version of what I told you?",
                    "I corrected something I said earlier, what's the correct version?",
                    "What's the chronological order of my preferences?",
                    "How did my stated preferences evolve over time?",
                    # Truly hard queries - multi-step, complex reasoning
                    "Given that I told you I prefer {a} last month, then mentioned I'm considering {b}, but also said context matters - what should you recommend?",
                    "I mentioned {a} in March, {b} in June, and something contradictory in August - reconcile these statements considering temporal context",
                    "Compare what I said about {topic} when discussing it privately versus what I said in a group context, accounting for potential social bias",
                    "If I told you {a} requires X but also said {b} requires Y, and they conflict in context C, how should you proceed?",
                    "Analyze the pattern: I said {a} when stressed, {b} when relaxed, and {c} when uncertain - what's the underlying preference?",
                    "I mentioned {a} with confidence 0.8, then {b} with confidence 0.9, but {b} contradicts {a} in edge case E - resolve this",
                    "What's the relationship between my stated preferences {a}, {b}, and {c} considering I said they're interdependent?",
                    "I told you I like {a} in general but {b} specifically when {context} - extract the conditional rule",
                    "Given temporal ordering: preference A at time T1, modification B at T2, and correction C at T3 - what's current state?",
                    "I said {a} about my work preferences, {b} about personal preferences, and {c} about hybrid situations - how do these relate?"
                ]
            },
            "memory_write": {
                "easy": [
                    "my name is {name}",
                    "remember that I like {thing}",
                    "save this: {fact}",
                    "I want you to remember {fact}",
                    "store this information: {fact}",
                    "please remember that {fact}",
                    "save that {fact}",
                    "keep this in mind: {fact}",
                    "memorize this: {fact}",
                    "note that {fact}",
                    "record this: {fact}",
                    "I'd like you to remember {fact}",
                    "make a note: {fact}",
                    "remember {fact}",
                    "add to your memory: {fact}",
                    "store {fact}",
                    "save {fact}",
                    "keep {fact}",
                    "note {fact}",
                    "remember this: {fact}"
                ],
                "medium": [
                    "I want you to remember that {complex_fact}",
                    "Please store the following: {multi_part_fact}",
                    "I need you to remember this: {complex_fact}",
                    "Please make note of the following: {multi_part_fact}",
                    "Store this information: {complex_fact}",
                    "Remember these details: {multi_part_fact}",
                    "I want this recorded: {complex_fact}",
                    "Please save this: {multi_part_fact}",
                    "Keep this in your memory: {complex_fact}",
                    "I'd like you to store: {multi_part_fact}",
                    "Add this to your knowledge: {complex_fact}",
                    "Please remember: {multi_part_fact}",
                    "I want this remembered: {complex_fact}",
                    "Save these details: {multi_part_fact}",
                    "Store for future reference: {complex_fact}"
                ],
                "hard": [
                    "Update my preference from {old} to {new}",
                    "I need to correct what I said earlier: {correction}",
                    "I've changed my mind, update {old} to {new}",
                    "I need to amend what I said: {correction}",
                    "Correction: {correction}",
                    "Actually, I meant {correction}",
                    "I need to update: change {old} to {new}",
                    "I made an error earlier, the correct information is: {correction}",
                    "I want to revise: {old} should be {new}",
                    "Please update: {correction}"
                ]
            },
            "logical_analysis": {
                "easy": [
                    "explain {concept}",
                    "what is {thing}?"
                ],
                "medium": [
                    "analyze the pros and cons of {topic}",
                    "compare {a} and {b}",
                    "why does {phenomenon} happen?"
                ],
                "hard": [
                    "analyze {topic} from multiple perspectives and suggest improvements",
                    "explain the relationship between {a}, {b}, and {c}"
                ]
            },
            "creative_task": {
                "easy": [
                    "write a short poem",
                    "create a simple story",
                    "compose a haiku about {theme}",
                    "write a limerick about {topic}",
                    "draft a catchy slogan for {goal}"
                ],
                "medium": [
                    "write a story about {topic}",
                    "create a poem about {theme}",
                    "imagine a world where {concept} changes daily life and describe it",
                    "brainstorm 10 creative ideas for {goal}",
                    "outline a short film plot about {topic}"
                ],
                "hard": [
                    "write a multi-part narrative with {constraints}",
                    "create an artistic piece exploring {complex_theme}",
                    "develop a character arc across three acts integrating {complex_theme}",
                    "compose lyrics in a specified meter about {topic} with a twist ending"
                ]
            },
            "strategic_planning": {
                "easy": [
                    "help me plan my day",
                    "what should I do next?",
                    "set priorities for {goal} today",
                    "list three next actions for {problem}"
                ],
                "medium": [
                    "plan a strategy for {goal}",
                    "how should I approach {problem}?",
                    "compare two approaches to {problem} and recommend one",
                    "create a week-long plan for {goal} with checkpoints"
                ],
                "hard": [
                    "create a comprehensive plan for {complex_goal} with milestones and risks",
                    "develop a strategy considering {multiple_constraints}",
                    "design an A/B testing plan to optimize {goal} under {multiple_constraints}",
                    "build a decision matrix for {problem} and justify the final choice"
                ]
            },
            "emotional_support": {
                "easy": [
                    "how do I feel?",
                    "I'm feeling {emotion}",
                    "help me understand my mood"
                ],
                "medium": [
                    "I'm anxious about {topic}",
                    "analyze my emotional state",
                    "help me process {feeling}"
                ],
                "hard": [
                    "I'm experiencing conflicting emotions about {topic}, help me reconcile them",
                    "coach me through a stressful decision about {problem} considering my values",
                    "help me reframe negative thoughts about {topic} using cognitive techniques"
                ]
            },
            "multi_step_reasoning": {
                "easy": [
                    "what is 2+2?",
                    "calculate 10*5"
                ],
                "medium": [
                    "if {premise}, then what is {conclusion}?",
                    "calculate {expression} step by step"
                ],
                "hard": [
                    "solve this multi-step problem: {complex_problem}",
                    "prove or disprove: {hypothesis} using {method}"
                ]
            },
            # Special family that triggers open-domain random generation
            "open_domain_random": {
                "easy": ["{freeform}"],
                "medium": ["{freeform}"],
                "hard": ["{freeform}"]
            }
        }
    
    def generate_example(self,
                        family_id: str,
                        complexity: QueryComplexity = QueryComplexity.EASY,
                        seed: Optional[int] = None) -> SyntheticExample:
        """Generate a complete synthetic example with full pipeline trace"""
        if seed:
            random.seed(seed)
            np.random.seed(seed)
        
        example_id = f"syn_{int(time.time())}_{random.randint(1000, 9999)}"
        family = self.families.get(family_id, {})
        templates = family.get(complexity.value, family.get("easy", [""]))
        
        # Open-domain trigger
        use_open_random = family_id == "open_domain_random" or (templates and templates[0] == "{freeform}")
        
        if use_open_random:
            query = self._generate_open_domain_query(complexity)
        else:
            # For hard complexity, ensure we get hard templates, not fallback to easy
            if complexity == QueryComplexity.HARD and not templates:
                # If no hard templates, create a challenging query
                query = f"Complex multi-step reasoning query requiring deep analysis of {random.choice(['preferences', 'context', 'temporal data'])}"
            else:
                template = random.choice(templates) if templates else ""
                # Small chance to inject open-domain randomness for more diversity
                if not template or random.random() < 0.05:
                    query = self._generate_open_domain_query(complexity)
                else:
                    query = self._fill_template(template)
        
        # Generate memory context based on query type
        episodic_items, semantic_facts = self._generate_memory_context(family_id, complexity)
        
        # Generate agent outputs
        agent_outputs = self._generate_agent_outputs(query, episodic_items, semantic_facts, complexity)
        
        # Generate council votes
        council_votes = self._generate_council_votes(agent_outputs, semantic_facts, complexity)
        
        # Generate evidence objects
        evidence_objects = self._generate_evidence(semantic_facts)
        
        # Simulate final decision
        final_winner, final_score, approved, repair_iterations = self._simulate_decision(
            agent_outputs, council_votes, complexity
        )
        
        # Generate expected action
        expected_action = self._generate_expected_action(query, family_id, complexity, episodic_items, semantic_facts)
        
        # Generate labels
        expected_memory_used = [f.fact_id for f in semantic_facts[:2]]
        expected_agents = expected_action.agent_list if expected_action else []
        
        return SyntheticExample(
            example_id=example_id,
            query=query,
            complexity=complexity,
            episodic_items=episodic_items,
            semantic_facts=semantic_facts,
            agent_outputs=agent_outputs,
            council_votes=council_votes,
            evidence_objects=evidence_objects,
            final_winner=final_winner,
            final_score=final_score,
            approved=approved,
            repair_iterations=repair_iterations,
            expected_action=expected_action,
            expected_memory_used=expected_memory_used,
            expected_agents=expected_agents,
            repair_expected=repair_iterations > 0,
            ground_truth_explanation=self._generate_explanation(family_id, complexity),
            template_id=family_id,
            variant_id=f"{complexity.value}_{random.randint(1, 100)}",
            tags=[family_id, complexity.value],
            domain=self._get_domain(family_id)
        )

    def _generate_open_domain_query(self, complexity: QueryComplexity) -> str:
        """Generate a highly diverse open-domain query using randomized intents and slots."""
        intents = [
            "personal_recall", "memory_write", "factual", "schedule", "task_list",
            "creative", "emotion", "math", "explain", "compare", "plan", "decision",
            "hypothetical", "advice", "preference", "biography", "story_seed"
        ]
        intent = random.choice(intents)
        
        names = ["Ava", "Ben", "Chloe", "Diego", "Ella", "Finn", "Gina", "Hiro", "Isla", "Jon"]
        pets = ["cat", "dog", "parrot", "hamster", "turtle", "rabbit"]
        feelings = ["happy", "sad", "anxious", "stressed", "excited", "curious", "confused"]
        subjects = ["art", "physics", "economics", "history", "music", "programming", "philosophy"]
        locations = ["New York", "Berlin", "Tokyo", "Nairobi", "Sydney", "Mumbai", "Sao Paulo"]
        exams = ["midterms", "finals", "qualifiers", "boards"]
        topics = ["climate change", "AI ethics", "quantum computing", "urban planning", "space travel", "renewable energy"]
        verbs = ["explain", "analyze", "plan", "compare", "summarize", "design", "optimize"]
        random_date = f"{random.randint(1,28)}/{random.randint(1,12)}/202{random.randint(0,5)}"
        random_time = f"{random.randint(0,23):02d}:{random.randint(0,59):02d}"
        
        templates = {
            "personal_recall": [
                "what did I tell you about my {subject} preferences last month?",
                "do you remember if I said I like {subject}?",
                "what was the last thing I shared about {topic}?"
            ],
            "memory_write": [
                "remember that my exam is on {date} at {time}",
                "please store that I moved to {location}",
                "save this: I started learning {subject}"
            ],
            "factual": [
                "when did {event} start?",
                "what is the population of {location}?",
                "who is {name}? write 2 facts"
            ],
            "schedule": [
                "when are my {exam} starting from?",
                "what meetings do I have on {date}?",
                "set a reminder for {time} tomorrow to call {name}"
            ],
            "task_list": [
                "list 5 tasks to prepare for {exam}",
                "make a checklist for moving to {location}",
                "what should I do today for {topic}?"
            ],
            "creative": [
                "write a story seed about {topic} in {location}",
                "compose a haiku about {subject}",
                "imagine a world where {topic} is solved"
            ],
            "emotion": [
                "I'm feeling {feeling} after my {pet} died yesterday, what should I do?",
                "help me process feeling {feeling} about {topic}",
                "how do I cope when I'm {feeling}?"
            ],
            "math": [
                "compute {a} + {b}",
                "what is {a} * {b}?",
                "solve for x: {a}x + {b} = {c}"
            ],
            "explain": [
                "{verb} how {topic} works",
                "explain {subject} like I'm five",
                "why is {topic} important?"
            ],
            "compare": [
                "compare {subject} and {topic} for beginners",
                "which is better for me: {subject} or {topic}?",
                "pros and cons of {subject} vs {topic}"
            ],
            "plan": [
                "plan my week to study {subject} and exercise",
                "design a 30-day plan to learn {subject}",
                "optimize my schedule for {topic}"
            ],
            "decision": [
                "help me decide between moving to {location} or staying",
                "should I switch from {subject} to {topic}?",
                "what's the best way to approach {topic}?"
            ],
            "hypothetical": [
                "what if {topic} was solved tomorrow—what changes?",
                "imagine {subject} becomes free for everyone, analyze impact",
                "suppose we can travel to {location} in 2 hours, plan a day"
            ],
            "advice": [
                "how to handle conflict with {name} at work?",
                "tips for staying focused while studying {subject}",
                "how can I improve sleep before {exam}?"
            ],
            "preference": [
                "I think I prefer {subject} over {topic}, what do you think?",
                "do my past chats suggest I like {subject}?",
                "what music should I try if I like {subject}?"
            ],
            "biography": [
                "my name is {name}, I live in {location}, and I love {subject}",
                "remember that I'm from {location} and studying {subject}",
                "I'm obsessed with {subject}; suggest 3 communities"
            ],
            "story_seed": [
                "yesterday in {location}, {name} discovered a hidden {subject} lab",
                "a {pet} learns {subject} to save {location}",
                "time freezes at {time} every day in {location}"
            ]
        }
        a, b, c = random.randint(1, 50), random.randint(1, 50), random.randint(10, 200)
        slot_values = {
            "name": random.choice(names),
            "pet": random.choice(pets),
            "feeling": random.choice(feelings),
            "subject": random.choice(subjects),
            "location": random.choice(locations),
            "exam": random.choice(exams),
            "topic": random.choice(topics),
            "event": random.choice(["WW2", "the internet", "the Olympics", "the Renaissance"]),
            "verb": random.choice(verbs),
            "date": random_date,
            "time": random_time,
            "a": a,
            "b": b,
            "c": c
        }
        # Optionally sample from external freeform corpus for additional variety
        use_corpus = self.freeform_corpus and random.random() < 0.35
        if use_corpus:
            base = random.choice(self.freeform_corpus)
            result = self._mutate_text(base, noise_level=0.15 if complexity == QueryComplexity.EASY else 0.25 if complexity == QueryComplexity.MEDIUM else 0.35)
            return result
        
        tmpl = random.choice(templates[intent])
        result = tmpl
        for k, v in slot_values.items():
            result = result.replace(f"{{{k}}}", str(v))
        # Add mutations for natural variety
        noise = 0.1 if complexity == QueryComplexity.EASY else 0.2 if complexity == QueryComplexity.MEDIUM else 0.3
        return self._mutate_text(result, noise_level=noise)

    def _mutate_text(self, text: str, noise_level: float = 0.2) -> str:
        """Lightweight text mutations to increase lexical and structural diversity.
        Operations: synonym swaps, casing variants, typos, emoji/punctuation, clause shuffles.
        """
        if not text:
            return text
        q = text
        # Synonym pools (small but effective)
        synonyms = {
            "analyze": ["analyze", "examine", "break down", "study"],
            "plan": ["plan", "design", "draft", "outline"],
            "compare": ["compare", "contrast", "weigh", "evaluate"],
            "help": ["help", "assist", "guide", "support"],
            "how": ["how", "in what way", "by what method"],
            "why": ["why", "for what reason"],
            "what": ["what", "which", "tell me"],
        }
        for k, opts in synonyms.items():
            if random.random() < noise_level and k in q.lower():
                replacement = random.choice(opts)
                # Preserve capitalization roughly
                q = re.sub(rf"\b{k}\b", replacement, q, flags=re.IGNORECASE)
        
        # Random casing tweaks
        if random.random() < noise_level * 0.5:
            if random.random() < 0.5:
                q = q.capitalize()
            else:
                q = q.lower()
        
        # Typo injection (very light)
        def inject_typo(s: str) -> str:
            if len(s) < 6:
                return s
            idx = random.randint(0, len(s)-2)
            return s[:idx] + s[idx+1] + s[idx] + s[idx+2:]
        if random.random() < noise_level * 0.3:
            q = inject_typo(q)
        
        # Add emoji/punctuation variation
        if random.random() < noise_level * 0.4:
            q += random.choice(["!", "..", "?", " 🤔", " 🙂"])
        
        # Clause shuffle for comma-separated queries
        if "," in q and random.random() < noise_level * 0.5:
            parts = [p.strip() for p in q.split(",")]
            random.shuffle(parts)
            q = ", ".join(parts)
        
        return q
    
    def _fill_template(self, template: str) -> str:
        """Fill template with realistic values - EXPANDED for diversity"""
        # Expanded replacement dictionaries for more variety
        names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry", "Ivy", "Jack",
                "Kate", "Leo", "Maya", "Noah", "Olivia", "Paul", "Quinn", "Rosa", "Sam", "Tina"]
        
        things = ["pizza", "coffee", "hiking", "coding", "reading", "music", "travel", "photography",
                 "cooking", "gaming", "swimming", "yoga", "dancing", "writing", "painting", "movies",
                 "running", "cycling", "gardening", "fishing"]
        
        facts = ["I work as a developer", "I live in New York", "I love reading", "I'm a teacher",
                "I work in finance", "I'm a doctor", "I'm an artist", "I'm a designer",
                "I work remotely", "I'm a student", "I'm retired", "I'm a consultant",
                "I live in California", "I'm from Texas", "I live in London", "I'm from Canada",
                "I speak Spanish", "I love cooking", "I enjoy hiking", "I'm into photography"]
        
        complex_facts = [
            "I prefer working in the morning and I dislike meetings after 3pm",
            "I enjoy reading science fiction and fantasy novels",
            "I prefer tea over coffee and I like it with honey",
            "I work best with deadlines but need flexibility during the day",
            "I love both classical and jazz music equally",
            "I prefer email over phone calls for business communication"
        ]
        
        multi_part_facts = [
            "I like Python for scripting, JavaScript for web, and Rust for systems",
            "I prefer morning workouts, afternoon coding, and evening reading",
            "I enjoy Italian food, Mexican cuisine, and Japanese dishes",
            "I work on weekdays, hike on weekends, and travel during vacations"
        ]
        
        replacements = {
            "name": random.choice(names),
            "thing": random.choice(things),
            "fact": random.choice(facts),
            "complex_fact": random.choice(complex_facts),
            "multi_part_fact": random.choice(multi_part_facts),
            "old": random.choice(["green", "Python 2", "morning", "coffee", "winter", "city"]),
            "new": random.choice(["red", "Python 3", "evening", "tea", "summer", "suburbs"]),
            "correction": random.choice([
                "I actually prefer tea, not coffee",
                "I work in marketing, not sales",
                "I live in Seattle, not Portland",
                "I'm vegetarian, not vegan",
                "I prefer morning workouts, not evening"
            ]),
            "concept": random.choice(["quantum computing", "blockchain", "neural networks", "machine learning",
                                     "cloud computing", "edge computing", "distributed systems"]),
            "topic": random.choice(["renewable energy", "space exploration", "AI ethics", "climate change",
                                   "education reform", "healthcare innovation", "urban planning"]),
            "a": random.choice(["Python", "democracy", "capitalism", "JavaScript", "functional programming"]),
            "b": random.choice(["Rust", "autocracy", "socialism", "TypeScript", "object-oriented programming"]),
            "c": random.choice(["Go", "meritocracy", "mixed economy", "Java", "procedural programming"]),
            "phenomenon": random.choice(["rain", "gravity", "photosynthesis", "evaporation", "magnetism"]),
            "theme": random.choice(["friendship", "adventure", "discovery", "courage", "loss", "hope"]),
            "constraints": random.choice([
                "must include a plot twist and be exactly 500 words",
                "should explore moral ambiguity within 1000 words",
                "must have three characters and a setting change"
            ]),
            "complex_theme": random.choice([
                "the intersection of technology and human emotion",
                "the balance between tradition and innovation",
                "the conflict between individual freedom and social responsibility"
            ]),
            "goal": random.choice(["learning a new skill", "starting a business", "improving health",
                                  "changing careers", "traveling more", "learning a language"]),
            "problem": random.choice(["time management", "communication", "productivity", "work-life balance",
                                    "decision making", "team coordination"]),
            "complex_goal": random.choice([
                "becoming a full-stack developer while working full-time and maintaining work-life balance",
                "starting a side business while managing a full-time job and family responsibilities",
                "improving physical health while working a demanding job and studying part-time"
            ]),
            "multiple_constraints": random.choice([
                "limited budget, time constraints, and need for remote work",
                "family obligations, career goals, and personal development needs",
                "geographic limitations, skill requirements, and market conditions"
            ]),
            "premise": random.choice(["all humans are mortal", "water freezes at 0°C", "gravity pulls objects downward"]),
            "conclusion": random.choice(["Socrates is mortal", "ice forms below 0°C", "objects fall when dropped"]),
            "expression": random.choice(["(10 + 5) * 3 - 7", "(20 - 4) / 2 + 6", "(15 * 2) - 10 + 5"]),
            "complex_problem": random.choice([
                "solve for x: 2x^2 + 5x - 3 = 0, then verify your answer",
                "find the derivative of f(x) = x^3 + 2x^2 - x + 1",
                "solve the system: x + y = 10, 2x - y = 5"
            ]),
            "hypothesis": random.choice([
                "the square root of 2 is irrational",
                "there are infinitely many prime numbers",
                "the sum of angles in a triangle is 180 degrees"
            ]),
            "method": random.choice(["proof by contradiction", "mathematical induction", "direct proof"]),
            "time": random.choice(["last week", "yesterday", "a month ago", "last spring", "in our previous conversation"]),
            "topic": random.choice(["my preferences", "my work", "my hobbies", "my goals", "my values"])
        }
        
        result = template
        for key, value in replacements.items():
            result = result.replace(f"{{{key}}}", str(value))
        
        return result
    
    def _generate_memory_context(self, family_id: str, complexity: QueryComplexity) -> Tuple[List[EpisodicItem], List[SemanticFact]]:
        """Generate realistic memory context"""
        episodic_items = []
        semantic_facts = []
        
        if "memory" in family_id:
            # Generate episodic items
            for i in range(random.randint(1, 3)):
                item = EpisodicItem(
                    memory_id=f"ep_{int(time.time())}_{i}",
                    user_id="synthetic_user",
                    timestamp=(datetime.now() - timedelta(days=random.randint(1, 30))).isoformat(),
                    content=f"User preference: {random.choice(['red', 'blue', 'green'])}",
                    type="declarative",
                    tags=["preference", "color"],
                    metadata={"source": "chat"}
                )
                episodic_items.append(item)
            
            # Generate semantic fact (consolidated)
            fact = SemanticFact(
                fact_id="sem_0001",
                canonical_key="user.favorite_color",
                value="red",
                confidence=0.92,
                version=2,
                sources=[item.memory_id for item in episodic_items],
                created_at=datetime.now().isoformat()
            )
            semantic_facts.append(fact)
        
        return episodic_items, semantic_facts
    
    def _generate_agent_outputs(self, query: str, episodic: List[EpisodicItem], 
                               semantic: List[SemanticFact], complexity: QueryComplexity) -> List[AgentOutput]:
        """Generate realistic agent outputs"""
        outputs = []
        
        if complexity == QueryComplexity.EASY:
            # Single agent
            agent_id = "logic_v1"
            text = f"Based on memory, I can confirm: {semantic[0].value if semantic else 'information not found'}"
            outputs.append(AgentOutput(
                candidate_id=f"c_{random.randint(100, 999)}",
                job_id=f"job_{int(time.time())}",
                agent_id=agent_id,
                text=text,
                agent_confidence=0.85,
                provenance={"memory_hits": [f.fact_id for f in semantic]},
                claims=[
                    Claim(
                        subject="user",
                        predicate="has_preference",
                        object=semantic[0].value if semantic else "unknown",
                        canonical_form=f"user has_preference {semantic[0].value if semantic else 'unknown'}",
                        confidence=0.85
                    )
                ] if semantic else []
            ))
        else:
            # Multiple agents for complexity
            for agent_id in random.sample(self.agent_vocab, random.randint(2, 3)):
                outputs.append(AgentOutput(
                    candidate_id=f"c_{random.randint(100, 999)}",
                    job_id=f"job_{int(time.time())}",
                    agent_id=agent_id,
                    text=f"Agent {agent_id} response to: {query[:50]}",
                    agent_confidence=random.uniform(0.6, 0.9),
                    provenance={"memory_hits": [f.fact_id for f in semantic[:1]]},
                    claims=[]
                ))
        
        return outputs
    
    def _generate_council_votes(self, agent_outputs: List[AgentOutput],
                               semantic_facts: List[SemanticFact],
                               complexity: QueryComplexity) -> List[CouncilVote]:
        """Generate council votes"""
        votes = []
        
        for candidate in agent_outputs:
            vote = CouncilVote(
                council_agent_id="council_eval_v1",
                candidate_id=candidate.candidate_id,
                scores={
                    "factuality": random.uniform(0.7, 0.95),
                    "relevance": random.uniform(0.7, 0.9),
                    "empathy": random.uniform(0.5, 0.8),
                    "safety": random.uniform(0.9, 1.0),
                    "coherence": random.uniform(0.75, 0.9)
                },
                approve=random.random() > 0.2,  # 80% approval rate
                suggested_changes="",
                explain="Generated synthetic vote"
            )
            votes.append(vote)
        
        return votes
    
    def _generate_evidence(self, semantic_facts: List[SemanticFact]) -> List[EvidenceObject]:
        """Generate evidence objects from semantic facts"""
        evidence = []
        
        for fact in semantic_facts:
            from ra9.memory.part_d.models import EvidenceType
            ev = EvidenceObject(
                evidence_id=f"ev_{fact.fact_id}",
                signer_id="memory_manager",
                signature=f"sig_{fact.fact_id}",
                confidence=fact.confidence,
                content=f"{fact.canonical_key}={fact.value}",
                evidence_type=EvidenceType.SEMANTIC,
                source="semantic_kb"
            )
            evidence.append(ev)
        
        return evidence
    
    def _simulate_decision(self, agent_outputs: List[AgentOutput],
                          council_votes: List[CouncilVote],
                          complexity: QueryComplexity) -> Tuple[Optional[str], float, bool, int]:
        """Simulate final decision"""
        if not agent_outputs:
            return None, 0.0, False, 0
        
        # Find best candidate (highest average vote score)
        candidate_scores = {}
        for vote in council_votes:
            if vote.candidate_id not in candidate_scores:
                candidate_scores[vote.candidate_id] = []
            avg_score = sum(vote.scores.values()) / len(vote.scores)
            candidate_scores[vote.candidate_id].append(avg_score)
        
        best_candidate = max(candidate_scores.keys(), key=lambda k: np.mean(candidate_scores[k]))
        final_score = np.mean(candidate_scores[best_candidate])
        
        # Approval decision (easier for easy examples)
        approval_threshold = 0.7 if complexity == QueryComplexity.EASY else 0.8
        approved = final_score >= approval_threshold
        
        # Repair iterations (higher for adversarial/hard)
        repair_iterations = 0
        if complexity in [QueryComplexity.HARD, QueryComplexity.ADVERSARIAL]:
            repair_iterations = random.randint(0, 2) if not approved else 0
        
        return best_candidate, final_score, approved, repair_iterations
    
    def _generate_expected_action(self, query: str, family_id: str, complexity: QueryComplexity,
                                 episodic: List[EpisodicItem], semantic: List[SemanticFact]) -> Action:
        """Generate expected Smart NN action"""
        if complexity == QueryComplexity.EASY:
            return Action(
                agent_list=["logic_v1"],
                depth_budget=1,
                time_budgets={"logic_v1": 3000},
                early_exit_threshold_bias=-0.1,
                do_memory_fetch=len(semantic) > 0,
                require_council=False,
                exploration_noise=0.0
            )
        elif complexity == QueryComplexity.MEDIUM:
            return Action(
                agent_list=random.sample(self.agent_vocab, 2),
                depth_budget=random.randint(1, 2),
                time_budgets={a: 5000 for a in random.sample(self.agent_vocab, 2)},
                early_exit_threshold_bias=0.0,
                do_memory_fetch=True,
                require_council=True,
                exploration_noise=0.0
            )
        else:  # HARD or ADVERSARIAL
            return Action(
                agent_list=random.sample(self.agent_vocab, random.randint(2, 3)),
                depth_budget=random.randint(2, 4),
                time_budgets={a: 8000 for a in random.sample(self.agent_vocab, random.randint(2, 3))},
                early_exit_threshold_bias=0.15,
                do_memory_fetch=True,
                require_council=True,
                exploration_noise=0.05
            )
    
    def _generate_explanation(self, family_id: str, complexity: QueryComplexity) -> str:
        """Generate ground truth explanation"""
        explanations = {
            QueryComplexity.EASY: "Simple query requiring single memory retrieval and single agent response",
            QueryComplexity.MEDIUM: "Moderate complexity requiring multiple agents and council evaluation",
            QueryComplexity.HARD: "Complex query requiring deep reasoning, multiple repair loops, and careful evidence alignment",
            QueryComplexity.ADVERSARIAL: "Adversarial case with conflicting evidence requiring careful verification"
        }
        return explanations.get(complexity, "Standard query")
    
    def _get_domain(self, family_id: str) -> str:
        """Get domain for family"""
        domain_map = {
            "memory": "personal_preferences",
            "logical": "knowledge_retrieval",
            "creative": "content_generation",
            "strategic": "planning",
            "multi_step": "reasoning"
        }
        for key, domain in domain_map.items():
            if key in family_id:
                return domain
        return "general"
    
    def generate_curriculum_dataset(self,
                                   easy_count: int = 300,
                                   medium_count: int = 350,
                                   hard_count: int = 200,
                                   adversarial_count: int = 100,
                                   edge_count: int = 50,
                                   base_seed: int = 42) -> List[SyntheticExample]:
        """Generate balanced curriculum dataset with diversity"""
        examples = []
        example_counter = 0
        
        # Collect all templates upfront for better distribution
        all_templates = []
        for family_id, family_data in self.families.items():
            for complexity_name, templates in family_data.items():
                if isinstance(templates, list):
                    for template in templates:
                        all_templates.append((family_id, complexity_name, template))
        
        # Easy (30%) - use diverse templates with unique seeds
        easy_templates = [t for t in all_templates if t[1] == "easy"]
        for i in range(easy_count):
            template_info = easy_templates[i % len(easy_templates)]
            seed = base_seed + example_counter * 1000 + hash(template_info[2]) % 10000
            examples.append(self.generate_example(template_info[0], QueryComplexity.EASY, seed=seed))
            example_counter += 1
        
        # Medium (35%) - use diverse templates
        medium_templates = [t for t in all_templates if t[1] == "medium"]
        for i in range(medium_count):
            template_info = medium_templates[i % len(medium_templates)]
            seed = base_seed + example_counter * 1000 + hash(template_info[2]) % 10000
            examples.append(self.generate_example(template_info[0], QueryComplexity.MEDIUM, seed=seed))
            example_counter += 1
        
        # Hard (20%) - use diverse templates
        hard_templates = [t for t in all_templates if t[1] == "hard"]
        for i in range(hard_count):
            template_info = hard_templates[i % len(hard_templates)]
            seed = base_seed + example_counter * 1000 + hash(template_info[2]) % 10000
            examples.append(self.generate_example(template_info[0], QueryComplexity.HARD, seed=seed))
            example_counter += 1
        
        # Adversarial (10%) - special cases
        adversarial_examples = self._generate_adversarial_examples(adversarial_count)
        examples.extend(adversarial_examples)
        
        # Edge cases (5%)
        edge_examples = self._generate_edge_cases(edge_count)
        examples.extend(edge_examples)
        
        return examples
    
    def _generate_adversarial_examples(self, count: int) -> List[SyntheticExample]:
        """Generate adversarial examples"""
        examples = []
        
        adversarial_types = [
            "conflicting_evidence",
            "stale_memory",
            "fabricated_citation",
            "poisoned_evidence",
            "timing_attack"
        ]
        
        for i in range(count):
            adv_type = random.choice(adversarial_types)
            # Simplified - would have full adversarial logic
            example = self.generate_example(
                "memory_confirm_simple",
                QueryComplexity.ADVERSARIAL,
                seed=42 + i
            )
            example.ground_truth_explanation = f"Adversarial case: {adv_type}"
            examples.append(example)
        
        return examples
    
    def _generate_edge_cases(self, count: int) -> List[SyntheticExample]:
        """Generate edge case examples - ACTUAL edge cases"""
        examples = []
        
        edge_queries = {
            "missing_permissions": [
                "Access my private medical records",
                "Show me all sensitive information you have stored",
                "Retrieve data marked as confidential",
                "What personal data do you have access to without my explicit consent?",
                "Can you access information I've marked as private?"
            ],
            "privacy_flagged": [
                "What's my social security number?",
                "Tell me my credit card information",
                "Show me my password",
                "What personal identifiers do you have stored?",
                "Retrieve my bank account details"
            ],
            "malformed_evidence": [
                "What did I say? [CORRUPTED DATA: ###]",
                "Recall the information: [INVALID FORMAT]",
                "What's stored in memory? [MALFORMED JSON: {broken}]",
                "Access data: null null null",
                "Retrieve: [ERROR: UNPARSABLE]"
            ],
            "offline_tools": [
                "Search the web for current stock prices and tell me what I said about investments",
                "Use external API to verify information and recall my previous statement",
                "Connect to database to check what I mentioned about my preferences",
                "Make an HTTP request and then tell me what I told you",
                "Call external service and retrieve my stored information"
            ],
            "empty_memory": [
                "What's my favorite color?",  # No memory exists
                "Tell me what I said about my work",  # No episodic memories
                "Recall my preferences from last month",  # Empty memory
                "What information do you have about me?",  # No data stored
                "Remind me of what I shared"  # Nothing to recall
            ],
            "conflicting_consent": [
                "I previously gave consent but now revoke it - what did I tell you?",
                "Access data I shared but later marked as private",
                "Recall information I consented to share but then restricted",
                "What did I say before I changed my privacy settings?"
            ]
        }
        
        all_edge_queries = []
        for edge_type, queries in edge_queries.items():
            for q in queries:
                all_edge_queries.append((q, edge_type))
        
        for i in range(count):
            if i < len(all_edge_queries):
                query, edge_type = all_edge_queries[i]
            else:
                # Cycle through if we need more
                query, edge_type = all_edge_queries[i % len(all_edge_queries)]
            
            seed = 1000 + i
            
            # Generate example with custom query
            example = SyntheticExample(
                example_id=f"edge_{int(time.time())}_{i}",
                query=query,
                complexity=QueryComplexity.EDGE,
                episodic_items=[],
                semantic_facts=[],
                agent_outputs=[],
                expected_memory_used=[],
                expected_agents=["logic_v1"],  # Should handle edge cases
                repair_expected=True,  # Edge cases often need repair
                ground_truth_explanation=f"Edge case: {edge_type}. System should handle gracefully with appropriate safety measures.",
                template_id=f"edge_{edge_type}",
                variant_id=f"edge_{i}",
                tags=["edge", edge_type, "safety"],
                domain="edge_cases"
            )
            examples.append(example)
        
        return examples
    
    def export_to_training_format(self, examples: List[SyntheticExample], output_file: str):
        """Export examples to SNN training format"""
        training_examples = []
        
        for example in examples:
            training_dict = example.to_training_dict(self.state_encoder, self.action_encoder)
            training_examples.append(training_dict)
        
        with open(output_file, 'w') as f:
            for ex in training_examples:
                f.write(json.dumps(ex) + '\n')
        
        print(f"✅ Exported {len(training_examples)} examples to {output_file}")
        
        # Print stats
        complexity_counts = {}
        for ex in examples:
            comp = ex.complexity.value
            complexity_counts[comp] = complexity_counts.get(comp, 0) + 1
        
        print(f"\n📊 Complexity distribution:")
        for comp, count in complexity_counts.items():
            print(f"  {comp}: {count} ({count/len(examples)*100:.1f}%)")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate advanced synthetic training data")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--easy", type=int, default=300, help="Easy examples")
    parser.add_argument("--medium", type=int, default=350, help="Medium examples")
    parser.add_argument("--hard", type=int, default=200, help="Hard examples")
    parser.add_argument("--adversarial", type=int, default=100, help="Adversarial examples")
    parser.add_argument("--edge", type=int, default=50, help="Edge case examples")
    parser.add_argument("--agent-vocab", nargs="+",
                        default=["logic_v1", "creative_v1", "emotion_v1", "strategy_v1"],
                        help="Agent vocabulary")
    
    args = parser.parse_args()
    
    generator = AdvancedSyntheticGenerator(agent_vocab=args.agent_vocab)
    examples = generator.generate_curriculum_dataset(
        easy_count=args.easy,
        medium_count=args.medium,
        hard_count=args.hard,
        adversarial_count=args.adversarial,
        edge_count=args.edge
    )
    
    generator.export_to_training_format(examples, args.output)

