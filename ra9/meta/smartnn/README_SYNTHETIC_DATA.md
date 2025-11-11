# Synthetic Data Generation System for RA9 Smart NN

Production-ready synthetic data generation system following comprehensive best practices.

## Quick Start

```bash
# Generate balanced curriculum dataset (1000 examples)
python scripts/generate_synthetic_dataset.py \
    --output synthetic_dataset.jsonl \
    --easy 300 --medium 350 --hard 200 --adversarial 100 --edge 50 \
    --validate --compute-metrics --metrics-output metrics.json

# Generate with additional adversarial examples
python scripts/generate_synthetic_dataset.py \
    --output dataset.jsonl \
    --extra-adversarial 60 \
    --validate --compute-metrics

# Generate with permutations for diversity
python scripts/generate_synthetic_dataset.py \
    --output dataset.jsonl \
    --apply-permutations --permutation-limit 200
```

## Architecture

### Core Components

1. **`synthetic_advanced.py`**: Main generator with curriculum support
   - 50+ base query families
   - Easy → Medium → Hard → Adversarial → Edge progression
   - Full pipeline trace generation

2. **`adversarial_generator.py`**: Specialized adversarial cases
   - Conflicting evidence
   - Memory staleness
   - Fabricated citations
   - Poisoned evidence
   - Timing attacks
   - Permission denied

3. **`permutation_engine.py`**: Controlled variations
   - Tone swaps (formal, casual, playful, angry)
   - Typo injection (configurable rates)
   - Slang injection
   - Complexity bumps

4. **`schema_validator.py`**: Quality assurance
   - Validates against canonical schemas
   - Ensures replayability

5. **`pipeline_test_harness.py`**: Full pipeline testing
   - Exercises complete RA9 pipeline
   - Validates expected behaviors

6. **`evaluation_metrics.py`**: Dataset quality metrics
   - Completeness
   - Coverage
   - Consistency
   - Difficulty calibration
   - Adversarial robustness
   - Privacy checks
   - SNN-specific metrics

## Data Schemas

### EpisodicItem
```json
{
  "memory_id": "ep_2025_0001",
  "user_id": "anon_user_001",
  "timestamp": "2025-11-01T12:23:45Z",
  "content": "User: My favorite color is red.",
  "type": "declarative",
  "tags": ["preference", "color"],
  "metadata": {"source":"chat"},
  "privacy_flags": {"sensitive": false, "consent": true}
}
```

### SemanticFact
```json
{
  "fact_id":"sem_0001",
  "canonical_key":"user.favorite_color",
  "value":"red",
  "confidence":0.92,
  "version":2,
  "sources":["ep_2025_0001"],
  "created_at":"2025-11-02T01:10:00Z",
  "privacy_level":"private"
}
```

### Training Format
```json
{
  "state": [0.1, 0.2, ...],
  "action": [1.0, 0.0, ...],
  "reward": {
    "correctness_score": 1.0,
    "total_reward": 0.8,
    "approved": true,
    "speculative": false
  },
  "metadata": {
    "event_id": "syn_123",
    "query": "What's my favorite color?",
    "complexity": "easy",
    "ground_truth": {...}
  }
}
```

## Curriculum Distribution

- **Easy (30%)**: Direct facts, single memory read, quick approval
- **Medium (35%)**: Multi-agent, one repair loop, temporal reasoning
- **Hard (20%)**: Deep reasoning, multi-turn, cross-referenced evidence
- **Adversarial (10%)**: Contradictory evidence, malicious patterns
- **Edge (5%)**: Missing permissions, privacy flags, malformed data

## Quality Principles

1. **Diversity first**: Vary intent, tone, domain, complexity
2. **Use the whole stack**: Each example exercises 2+ subsystems
3. **Canonicalization**: Strict JSON with schema validation
4. **Label provenance**: Record generator version, seed, template
5. **Automated verification**: Unit tests for each example
6. **Privacy by design**: No real PII, simulated identities
7. **Balanced mix**: Controlled percentages of difficulty levels

## Advanced Usage

### Custom Query Families

Extend `AdvancedSyntheticGenerator._initialize_families()`:

```python
"custom_family": {
    "easy": ["template 1", "template 2"],
    "medium": ["complex template"],
    "hard": ["very complex template with {variables}"]
}
```

### Custom Adversarial Types

Extend `AdversarialGenerator`:

```python
def generate_custom_adversarial(self, seed=None):
    # Your adversarial logic
    return SyntheticExample(...)
```

### Permutation Strategies

```python
from ra9.meta.smartnn.permutation_engine import PermutationEngine

engine = PermutationEngine(seed=42)
variants = engine.apply_all_permutations(
    base_text="What's my favorite color?",
    tones=["formal", "casual"],
    typo_rate="medium",
    slang_rate=0.2,
    complexity="high"
)
```

## Evaluation

### Compute Metrics
```bash
python -m ra9.meta.smartnn.evaluation_metrics \
    --input dataset.jsonl \
    --output metrics.json
```

### Expected Metrics

- **Completeness**: >90% examples with all artifacts
- **Coverage**: Balanced distribution across complexities
- **Consistency**: >95% match oracle expectations
- **Difficulty Calibration**: Easy > Medium > Hard > Adversarial
- **Adversarial Robustness**: >80% correct handling
- **Privacy Pass Rate**: 100% (no PII leakage)

## Integration with Training

```bash
# 1. Generate synthetic data
python scripts/generate_synthetic_dataset.py --output synthetic.jsonl

# 2. Export real traces (optional - combine with synthetic)
python -m ra9.meta.smartnn.data_export --output real_traces.jsonl

# 3. Combine datasets
cat synthetic.jsonl real_traces.jsonl > combined.jsonl

# 4. Train Smart NN
python -m ra9.meta.smartnn.train_imitation \
    --data combined.jsonl \
    --output smartnn_model.pt
```

## Continuous Generation

Set up automated generation pipeline:

```bash
# Daily generation job
0 2 * * * python scripts/generate_synthetic_dataset.py \
    --output /data/synthetic/daily_$(date +\%Y\%m\%d).jsonl \
    --easy 1000 --medium 1500 --hard 500 \
    --validate --compute-metrics
```

## Troubleshooting

### Low Completeness Score
- Check that all examples have `state`, `action`, `reward`, `metadata`
- Ensure proper schema conversion

### Poor Difficulty Calibration
- Verify that hard examples actually have lower success rates
- Adjust `_simulate_decision` logic in generator

### Privacy Failures
- Review query templates for PII patterns
- Add more PII keywords to detection list

## Next Steps

1. **Scale Up**: Increase base families to 200+
2. **LLM Paraphrasing**: Integrate Ollama for natural variations
3. **Human QA**: Set up annotation tool for high-impact cases
4. **Automation**: Full CI/CD pipeline for generation → validation → training
5. **Evaluation Harness**: Continuous benchmark on validation set

## References

- `SMARTNN_SYNTHETIC_DATA_GUIDE.md`: Comprehensive guide
- `SMARTNN_DATA_QUALITY_GUIDE.md`: Data quality best practices
- `SMARTNN_TRAINING_GUIDE.md`: Training procedures

