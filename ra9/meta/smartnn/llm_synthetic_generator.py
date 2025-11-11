"""
LLM-Powered Synthetic Data Generator

Uses Gemini to generate diverse, high-quality synthetic training examples.
Much better than templates - creates truly unique, natural examples.
"""

import json
import random
import time
from typing import List, Dict, Any, Optional
from dataclasses import asdict

from .synthetic_advanced import SyntheticExample, EpisodicItem, SemanticFact, QueryComplexity
from .state_encoder import StateEncoder
from .action_schema import ActionEncoder, Action
from ra9.memory.part_d.models import AgentOutput, Claim


class LLMSyntheticGenerator:
    """Generate synthetic data using LLM (Gemini) for diversity and quality"""
    
    def __init__(self, llm_adapter=None, agent_vocab=None):
        """
        Initialize with LLM adapter
        
        Args:
            llm_adapter: LLM adapter (e.g., GeminiAdapter) for text generation
            agent_vocab: List of agent IDs for action encoding
        """
        self.llm_adapter = llm_adapter
        self.state_encoder = StateEncoder()
        self.agent_vocab = agent_vocab or ["logic_v1", "creative_v1", "emotion_v1", "strategy_v1"]
        
        if self.llm_adapter is None:
            # Try to import default
            try:
                from ra9.llm.adapter import LLMAdapter
                from ra9.config import RA9Config
                config = RA9Config()
                self.llm_adapter = LLMAdapter(config=config)
            except Exception as e:
                print(f"Warning: Could not initialize LLM adapter: {e}")
                print("   LLM generation will be disabled. Install/setup LLM adapter first.")
                self.llm_adapter = None
    
    def generate_diverse_query(self, 
                              family_id: str,
                              complexity: QueryComplexity,
                              seed_template: Optional[str] = None,
                              num_variations: int = 1) -> List[str]:
        """
        Use LLM to generate diverse query variations - OPTIMIZED
        
        Args:
            family_id: Query family (e.g., "memory_confirm", "logical_analysis")
            complexity: Query complexity level
            seed_template: Optional template to base variations on
            num_variations: Number of unique variations to generate
            
        Returns:
            List of unique, natural queries
        """
        if not self.llm_adapter:
            return [seed_template] if seed_template else [f"User query about {family_id}"]
        
        # Build optimized prompt for query generation
        family_examples = {
            "memory_confirm": {
                "easy": ["What's my name?", "Tell me my favorite color", "What did I say I like?"],
                "medium": ["Can you remind me what I told you about my preferences?", "Recall the information I shared earlier"],
                "hard": ["I told you something changed last month, can you confirm the current state?", "Compare what I said about X versus Y"]
            },
            "memory_write": {
                "easy": ["My name is Alice", "Remember I like pizza", "Save this: I work as a developer"],
                "medium": ["I want you to remember that I prefer morning meetings", "Please store: I'm learning Python"],
                "hard": ["Update my preference from Python to Rust", "I need to correct what I said: I actually prefer tea"]
            },
            "logical_analysis": {
                "easy": ["Explain quantum computing", "What is blockchain?"],
                "medium": ["Analyze the pros and cons of remote work", "Compare Python and JavaScript"],
                "hard": ["Analyze the relationship between AI, ethics, and regulation from multiple perspectives"]
            },
            "creative_task": {
                "easy": ["Write a short poem", "Create a simple story"],
                "medium": ["Write a story about adventure", "Create a poem about friendship"],
                "hard": ["Write a multi-part narrative exploring the intersection of technology and human emotion"]
            },
            "strategic_planning": {
                "easy": ["Help me plan my day", "What should I do next?"],
                "medium": ["Plan a strategy for learning a new skill", "How should I approach improving my productivity?"],
                "hard": ["Create a comprehensive plan for career transition considering time, budget, and family constraints"]
            },
            "multi_step_reasoning": {
                "easy": ["What is 2+2?", "Calculate 10*5"],
                "medium": ["If all humans are mortal and Socrates is human, what can we conclude?", "Solve: (10+5)*3-7"],
                "hard": ["Prove that the square root of 2 is irrational using proof by contradiction"]
            }
        }
        
        # Get family base
        family_base = family_id.split("_")[0] if "_" in family_id else family_id
        examples = family_examples.get(family_base, {}).get(complexity.value, [])
        
        # Build concise, clear prompt
        prompt = f"""Generate {num_variations} unique, natural user query{"ies" if num_variations > 1 else ""} for an AI assistant.

Type: {family_base.replace("_", " ")}
Complexity: {complexity.value}

"""
        
        if examples:
            prompt += f"Examples:\n"
            for ex in examples[:2]:
                prompt += f"- {ex}\n"
            prompt += "\n"
        
        prompt += f"""Generate {num_variations} similar but DIFFERENT query{"ies" if num_variations > 1 else ""}. 
Output ONLY the query text, one per line, no numbering or bullets.

Example output format:
What's my favorite programming language?
Can you remind me what I told you about my career goals?

NOW GENERATE:"""
        
        try:
            # Use async streaming - collect all tokens
            import asyncio
            
            # Get or create event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_closed():
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            async def get_response():
                full_response = ""
                # Force gemini-2.0-flash for speed
                model = getattr(self.llm_adapter.config, 'gemini_model', 'gemini-2.0-flash')
                if 'gemini' not in model.lower():
                    model = 'gemini-2.0-flash'
                
                async for token in self.llm_adapter.generate_stream(
                    prompt=prompt,
                    model=model,
                    params={"temperature": 0.8, "top_p": 0.9, "max_output_tokens": 200}
                ):
                    full_response += token
                return full_response
            
            response = loop.run_until_complete(get_response())
            
            # Improved parsing
            queries = []
            for line in response.split('\n'):
                line = line.strip()
                if not line:
                    continue
                
                # Remove common prefixes
                for prefix in ['1.', '2.', '3.', '4.', '5.', '- ', '* ', '• ']:
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                
                # Remove quotes
                line = line.strip('"\'')
                
                # Valid query check
                if len(line) > 10 and not line.lower().startswith(('example', 'note:', 'here', 'output')):
                    queries.append(line)
            
            # Fallback if no valid queries
            if not queries:
                # Try to extract meaningful sentences
                sentences = [s.strip() for s in response.split('.') if len(s.strip()) > 10]
                queries = sentences[:num_variations]
            
            # Ensure we have enough queries
            while len(queries) < num_variations and seed_template:
                queries.append(seed_template)
            
            return queries[:num_variations] if queries else ([f"User query about {family_id}"] * num_variations)
            
        except Exception as e:
            print(f"Warning: LLM query generation failed: {e}")
            return [seed_template] if seed_template else []
    
    def generate_memory_context(self, query: str, family_id: str) -> tuple[List[EpisodicItem], List[SemanticFact]]:
        """Use LLM to generate realistic memory context - OPTIMIZED"""
        if not self.llm_adapter or "memory" not in family_id.lower():
            # Fast fallback for non-memory queries
            return self._generate_simple_memory_context(family_id)
        
        # Optimized prompt - shorter and clearer
        prompt = f"""Query: "{query}"

Generate memory context as JSON only:

{{
  "episodic_items": [{{"content": "user said...", "tags": ["tag1"], "type": "declarative"}}],
  "semantic_facts": [{{"canonical_key": "user.key", "value": "value", "confidence": 0.9}}]
}}"""
        
        try:
            # Use async streaming - optimized
            import asyncio
            
            # Get or create event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_closed():
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            async def get_response():
                full_response = ""
                # Force gemini-2.0-flash for speed
                model = getattr(self.llm_adapter.config, 'gemini_model', 'gemini-2.0-flash')
                if 'gemini' not in model.lower():
                    model = 'gemini-2.0-flash'
                
                async for token in self.llm_adapter.generate_stream(
                    prompt=prompt,
                    model=model,
                    params={"temperature": 0.7, "max_output_tokens": 300}
                ):
                    full_response += token
                return full_response
            
            response = loop.run_until_complete(get_response())
            
            # Try to extract JSON from response
            import re
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
                
                episodic_items = []
                for i, item in enumerate(data.get("episodic_items", [])):
                    episodic_items.append(EpisodicItem(
                        memory_id=f"ep_llm_{int(time.time())}_{i}",
                        user_id="synthetic_user",
                        timestamp=(time.time() - random.randint(1, 30) * 86400),  # Days ago
                        content=item.get("content", ""),
                        type=item.get("type", "declarative"),
                        tags=item.get("tags", [])
                    ))
                
                semantic_facts = []
                for i, fact in enumerate(data.get("semantic_facts", [])):
                    semantic_facts.append(SemanticFact(
                        fact_id=f"sem_llm_{int(time.time())}_{i}",
                        canonical_key=fact.get("canonical_key", ""),
                        value=fact.get("value", ""),
                        confidence=fact.get("confidence", 0.9)
                    ))
                
                return episodic_items, semantic_facts
            
        except Exception as e:
            print(f"Warning: LLM memory generation failed: {e}")
        
        # Fallback
        return self._generate_simple_memory_context(family_id)
    
    def _generate_simple_memory_context(self, family_id: str) -> tuple[List[EpisodicItem], List[SemanticFact]]:
        """Fallback simple memory context generation"""
        episodic_items = []
        semantic_facts = []
        
        if "memory" in family_id:
            item = EpisodicItem(
                memory_id=f"ep_simple_{int(time.time())}",
                user_id="synthetic_user",
                timestamp=time.time() - 86400,
                content="User preference stored",
                type="declarative",
                tags=["preference"]
            )
            episodic_items.append(item)
            
            fact = SemanticFact(
                fact_id=f"sem_simple_{int(time.time())}",
                canonical_key="user.preference",
                value="example",
                confidence=0.9
            )
            semantic_facts.append(fact)
        
        return episodic_items, semantic_facts
    
    def generate_example_with_llm(self,
                                  family_id: str,
                                  complexity: QueryComplexity,
                                  seed_template: Optional[str] = None,
                                  seed: Optional[int] = None) -> SyntheticExample:
        """
        Generate a complete synthetic example using LLM
        
        This creates truly unique, natural examples rather than template-based ones.
        """
        if seed:
            random.seed(seed)
        
        example_id = f"llm_{int(time.time())}_{random.randint(1000, 9999)}"
        
        # Generate diverse query using LLM
        queries = self.generate_diverse_query(
            family_id=family_id,
            complexity=complexity,
            seed_template=seed_template,
            num_variations=1
        )
        
        if not queries:
            # Fallback to seed template
            query = seed_template or f"Example query for {family_id}"
        else:
            query = queries[0]
        
        # Generate memory context using LLM
        episodic_items, semantic_facts = self.generate_memory_context(query, family_id)
        
        # Generate agent outputs (simplified - could also use LLM)
        agent_outputs = self._generate_agent_outputs_simple(query, episodic_items, semantic_facts, complexity)
        
        # Generate expected action (simplified)
        expected_action = self._generate_expected_action_simple(query, family_id, complexity)
        
        return SyntheticExample(
            example_id=example_id,
            query=query,
            complexity=complexity,
            episodic_items=episodic_items,
            semantic_facts=semantic_facts,
            agent_outputs=agent_outputs,
            expected_memory_used=[f.fact_id for f in semantic_facts[:2]],
            expected_agents=expected_action.agent_list if expected_action else [],
            ground_truth_explanation=f"LLM-generated example for {family_id} at {complexity.value} complexity",
            template_id=f"{family_id}_llm",
            variant_id=f"llm_{random.randint(1, 10000)}",
            tags=[family_id, complexity.value, "llm_generated"],
            domain=self._get_domain(family_id)
        )
    
    def _generate_agent_outputs_simple(self, query: str, episodic: List[EpisodicItem],
                                      semantic: List[SemanticFact], complexity: QueryComplexity) -> List[AgentOutput]:
        """Generate simplified agent outputs"""
        # Simplified version - could enhance with LLM too
        outputs = []
        agent_id = "logic_v1"
        
        text = f"Response to: {query[:50]}..."
        if semantic:
            text = f"Based on memory, {text}"
        
        outputs.append(AgentOutput(
            candidate_id=f"c_{random.randint(100, 999)}",
            job_id=f"job_{int(time.time())}",
            agent_id=agent_id,
            text=text,
            agent_confidence=0.85,
            provenance={"memory_hits": [f.fact_id for f in semantic]}
        ))
        
        return outputs
    
    def _generate_expected_action_simple(self, query: str, family_id: str, 
                                        complexity: QueryComplexity) -> Action:
        """Generate simplified expected action"""
        agent_vocab = ["logic_v1", "creative_v1", "emotion_v1", "strategy_v1"]
        
        if complexity == QueryComplexity.EASY:
            return Action(
                agent_list=["logic_v1"],
                depth_budget=1,
                time_budgets={"logic_v1": 3000},
                early_exit_threshold_bias=-0.1,
                do_memory_fetch=len(family_id) > 0,
                require_council=False,
                exploration_noise=0.0
            )
        else:
            return Action(
                agent_list=random.sample(agent_vocab, 2),
                depth_budget=2,
                time_budgets={a: 5000 for a in random.sample(agent_vocab, 2)},
                early_exit_threshold_bias=0.0,
                do_memory_fetch=True,
                require_council=True,
                exploration_noise=0.0
            )
    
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
    
    def generate_diverse_dataset(self,
                                family_ids: List[str],
                                complexity_counts: Dict[QueryComplexity, int],
                                seed_templates: Optional[Dict[str, List[str]]] = None,
                                base_seed: int = 42,
                                batch_size: int = 5) -> List[SyntheticExample]:
        """
        Generate diverse dataset using LLM - OPTIMIZED with batch processing
        
        Args:
            family_ids: List of query families to generate
            complexity_counts: Dict mapping complexity to count
            seed_templates: Optional dict of family_id -> list of seed templates
            base_seed: Base seed for reproducibility
            batch_size: Generate queries in batches for speed
        """
        examples = []
        example_counter = 0
        
        # Batch generate queries for speed
        all_queries_to_generate = []
        query_metadata = []
        
        for complexity, count in complexity_counts.items():
            for i in range(count):
                family_id = family_ids[i % len(family_ids)]
                seed_template = None
                if seed_templates and family_id in seed_templates:
                    templates = seed_templates[family_id]
                    seed_template = templates[i % len(templates)]
                
                all_queries_to_generate.append((family_id, complexity, seed_template))
                query_metadata.append((base_seed + example_counter * 1000 + i, i))
                example_counter += 1
        
        # Generate queries in batches
        print(f"   Generating {len(all_queries_to_generate)} examples in batches of {batch_size}...")
        
        for batch_start in range(0, len(all_queries_to_generate), batch_size):
            batch = all_queries_to_generate[batch_start:batch_start + batch_size]
            batch_meta = query_metadata[batch_start:batch_start + batch_size]
            
            # Generate batch
            for (family_id, complexity, seed_template), (seed, idx) in zip(batch, batch_meta):
                try:
                    example = self.generate_example_with_llm(
                        family_id=family_id,
                        complexity=complexity,
                        seed_template=seed_template,
                        seed=seed
                    )
                    examples.append(example)
                    
                    # Progress indicator
                    if (idx + 1) % 10 == 0:
                        print(f"      Generated {idx + 1}/{len(all_queries_to_generate)} examples...")
                except Exception as e:
                    print(f"      Warning: Failed to generate example {idx + 1}: {e}")
                    # Fallback to simple example
                    from .synthetic_advanced import SyntheticExample, EpisodicItem, SemanticFact
                    example = SyntheticExample(
                        example_id=f"fallback_{int(time.time())}_{idx}",
                        query=seed_template or f"User query about {family_id}",
                        complexity=complexity,
                        episodic_items=[],
                        semantic_facts=[],
                        ground_truth_explanation=f"Fallback example for {family_id}",
                        template_id=f"{family_id}_fallback"
                    )
                    examples.append(example)
            
            # Small delay between batches (not every single example)
            if batch_start + batch_size < len(all_queries_to_generate):
                time.sleep(0.2)  # Reduced delay
        
        return examples
    
    def export_to_training_format(self, examples: List[SyntheticExample], output_file: str):
        """Export examples to SNN training format (same as AdvancedSyntheticGenerator)"""
        from .action_schema import ActionEncoder
        
        action_encoder = ActionEncoder(agent_vocab=self.agent_vocab if hasattr(self, 'agent_vocab') else None)
        
        import json
        training_examples = []
        
        for example in examples:
            training_dict = example.to_training_dict(self.state_encoder, action_encoder)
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


def create_llm_generator():
    """Factory to create LLM generator with proper initialization"""
    try:
        from ra9.llm.adapter import LLMAdapter
        from ra9.config import RA9Config
        
        config = RA9Config()
        adapter = LLMAdapter(config=config)
        return LLMSyntheticGenerator(llm_adapter=adapter)
    except Exception as e:
        print(f"Warning: Could not create LLM generator: {e}")
        print("   Falling back to template-based generation")
        return LLMSyntheticGenerator(llm_adapter=None)

