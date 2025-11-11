"""
Permutation Engine for Synthetic Data

Applies controlled variations:
- Tone swap (formal, casual, angry, playful)
- Noise injection (typos, slang)
- Complexity bump (nested clauses, math, constraints)
- Cross-domain combination
"""

from typing import List, Dict, Any, Optional
import random
import re


class PermutationEngine:
    """Applies controlled permutations to base templates"""
    
    TONE_PATTERNS = {
        "formal": {
            "what's": "what is",
            "I'm": "I am",
            "don't": "do not",
            "can't": "cannot",
            "won't": "will not"
        },
        "casual": {
            "what is": "what's",
            "I am": "I'm",
            "do not": "don't",
            "cannot": "can't",
            "will not": "won't",
            "please": "",
            "could you": "can you"
        },
        "playful": {
            "what": "whut",
            "hello": "hey there",
            "remember": "don't forget",
            "tell me": "spill the beans"
        },
        "angry": {
            "please": "",
            "could you": "you better",
            "help me": "fix this",
            "remember": "you better remember"
        }
    }
    
    TYPO_RATES = {
        "low": 0.01,  # 1% character typos
        "medium": 0.03,  # 3%
        "high": 0.05   # 5%
    }
    
    SLANG_REPLACEMENTS = {
        "thanks": ["thx", "ty", "tysm"],
        "please": ["pls", "plz"],
        "you": ["u"],
        "are": ["r"],
        "why": ["y"],
        "because": ["cuz", "bc"]
    }
    
    def __init__(self, seed: Optional[int] = None):
        if seed:
            random.seed(seed)
    
    def apply_tone_swap(self, text: str, target_tone: str) -> str:
        """Swap tone of text"""
        if target_tone not in self.TONE_PATTERNS:
            return text
        
        result = text
        patterns = self.TONE_PATTERNS[target_tone]
        
        for old, new in patterns.items():
            result = re.sub(rf'\b{re.escape(old)}\b', new, result, flags=re.IGNORECASE)
        
        return result
    
    def inject_typos(self, text: str, rate: str = "low") -> str:
        """Inject typos at specified rate"""
        if rate not in self.TYPO_RATES:
            rate = "low"
        
        typo_rate = self.TYPO_RATES[rate]
        chars = list(text)
        
        # Common typo patterns
        typo_functions = [
            lambda c: c.swapcase() if c.isalpha() else c,  # Case swap
            lambda c: self._adjacent_char_swap(c) if c.isalpha() else c,  # Adjacent swap
            lambda c: self._random_char_sub(c) if c.isalpha() else c  # Random sub
        ]
        
        for i in range(len(chars)):
            if random.random() < typo_rate:
                typo_func = random.choice(typo_functions)
                chars[i] = typo_func(chars[i])
        
        return ''.join(chars)
    
    def _adjacent_char_swap(self, c: str) -> str:
        """Swap with adjacent character (simplified - doesn't actually swap)"""
        # Simplified: just return char (full impl would swap positions)
        return c
    
    def _random_char_sub(self, c: str) -> str:
        """Random character substitution"""
        if c.islower():
            return random.choice('abcdefghijklmnopqrstuvwxyz')
        elif c.isupper():
            return random.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        return c
    
    def inject_slang(self, text: str, slang_rate: float = 0.1) -> str:
        """Inject slang replacements"""
        words = text.split()
        result = []
        
        for word in words:
            clean_word = re.sub(r'[^\w]', '', word.lower())
            if clean_word in self.SLANG_REPLACEMENTS and random.random() < slang_rate:
                replacement = random.choice(self.SLANG_REPLACEMENTS[clean_word])
                # Preserve punctuation
                punct = re.sub(r'\w', '', word)
                result.append(replacement + punct)
            else:
                result.append(word)
        
        return ' '.join(result)
    
    def add_complexity(self, text: str, complexity_level: str = "medium") -> str:
        """Add complexity (nested clauses, constraints, etc.)"""
        if complexity_level == "low":
            return text
        
        # Add nested clauses
        if complexity_level in ["medium", "high"]:
            text = self._add_nested_clauses(text)
        
        # Add constraints
        if complexity_level == "high":
            text = self._add_constraints(text)
        
        return text
    
    def _add_nested_clauses(self, text: str) -> str:
        """Add nested clauses to text"""
        # Simplified: just prepend/append modifiers
        modifiers = [
            "Given that",
            "Assuming that",
            "In the case where",
            "When considering that"
        ]
        
        if random.random() < 0.3:
            modifier = random.choice(modifiers)
            text = f"{modifier} {text.lower()}, "
        
        return text
    
    def _add_constraints(self, text: str) -> str:
        """Add constraints to text"""
        constraints = [
            "within 24 hours",
            "with a budget of $100",
            "considering privacy concerns",
            "while maintaining compatibility",
            "in a distributed system"
        ]
        
        if random.random() < 0.4:
            constraint = random.choice(constraints)
            text = f"{text}, {constraint}"
        
        return text
    
    def cross_domain_combine(self, templates: List[str], max_combinations: int = 3) -> str:
        """Combine templates from different domains"""
        if len(templates) < 2:
            return templates[0] if templates else ""
        
        num_combinations = min(max_combinations, len(templates))
        selected = random.sample(templates, num_combinations)
        
        # Combine with connectors
        connectors = ["and", "also", "furthermore", "additionally"]
        result = selected[0]
        
        for i in range(1, len(selected)):
            connector = random.choice(connectors)
            result = f"{result} {connector} {selected[i]}"
        
        return result
    
    def apply_all_permutations(self, 
                              base_text: str,
                              tones: Optional[List[str]] = None,
                              typo_rate: Optional[str] = None,
                              slang_rate: float = 0.0,
                              complexity: Optional[str] = None) -> List[str]:
        """Apply all requested permutations"""
        if tones is None:
            tones = ["formal", "casual"]
        if typo_rate is None:
            typo_rate = "low"
        if complexity is None:
            complexity = "low"
        
        variants = []
        
        # Base variant
        variants.append(base_text)
        
        # Tone variants
        for tone in tones:
            tone_variant = self.apply_tone_swap(base_text, tone)
            variants.append(tone_variant)
        
        # Typo variants
        if typo_rate != "none":
            typo_variant = self.inject_typos(base_text, typo_rate)
            variants.append(typo_variant)
        
        # Slang variants
        if slang_rate > 0:
            slang_variant = self.inject_slang(base_text, slang_rate)
            variants.append(slang_variant)
        
        # Complexity variants
        if complexity != "low":
            complex_variant = self.add_complexity(base_text, complexity)
            variants.append(complex_variant)
        
        return list(set(variants))  # Remove duplicates


if __name__ == "__main__":
    engine = PermutationEngine(seed=42)
    
    base = "What is my favorite color?"
    
    variants = engine.apply_all_permutations(
        base_text=base,
        tones=["formal", "casual", "playful"],
        typo_rate="low",
        slang_rate=0.2,
        complexity="medium"
    )
    
    print("Base:", base)
    print("\nVariants:")
    for i, variant in enumerate(variants, 1):
        print(f"{i}. {variant}")

