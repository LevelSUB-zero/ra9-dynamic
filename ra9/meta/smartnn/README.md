# Smart NN Meta-Controller

Learned routing and decision system for RA9 that replaces brittle rule-based routing with adaptive neural policies.

## Overview

The Smart NN Meta-Controller learns to:
- Predict which agents to run for each query
- Set loop depth and time budgets
- Calibrate confidence scores
- Decide when to early-exit vs. trigger repair

This improves over static thresholds and rule-based routing by adapting to query patterns and system performance.

## Quick Start

### 1. Export Training Data

Export historical traces from reflective logs:

```bash
python -m ra9.meta.smartnn.data_export --output traces.jsonl --limit 5000
```

Or use the convenience script:

```bash
python scripts/validate_smartnn.py --export-data --data-file traces.jsonl --limit 5000
```

### 2. Train Model

Train a model using supervised imitation learning:

```bash
python -m ra9.meta.smartnn.train_imitation \
    --data traces.jsonl \
    --output smartnn_model.pth \
    --agent-vocab logic_v1 creative_v1 emotion_v1 strategy_v1 \
    --epochs 50 \
    --batch-size 64
```

Or use the validation script:

```bash
python scripts/validate_smartnn.py --train --data-file traces.jsonl --model-path smartnn_model.pth
```

### 3. Enable Smart NN

Set environment variables or update config:

```bash
export SMARTNN_ENABLED=true
export SMARTNN_MODEL_PATH=smartnn_model.pth
export SMARTNN_CANARY_PERCENTAGE=0.1  # Start with 10% traffic
```

### 4. Validate

Test the trained model:

```bash
python scripts/validate_smartnn.py --validate --model-path smartnn_model.pth
```

## Architecture

### State Encoder

Extracts features from:
- Query: length, tokens, intent embeddings, mode, question words
- Context: memory hit count, relevance scores
- APT stats: agent performance metrics
- System: available budgets, load
- Safety: PII flags, safety prechecks

Output: Compact feature vector (~160 dimensions)

### Action Schema

Structured action space:
- `agent_list`: Which agents to run
- `depth_budget`: Loop depth (1-5)
- `time_budgets`: Per-agent time limits (ms)
- `early_exit_threshold_bias`: Adjust early exit threshold
- `do_memory_fetch`: Whether to fetch from memory
- `require_council`: Whether council evaluation is required
- `exploration_noise`: Temperature for diversity

### Model Architecture

Lightweight MLP:
- Input: State vector
- Hidden: 256 → 128 (with LayerNorm)
- Output heads: Separate heads for each action component
- Loss: Multi-component (BCE for classification, MSE for regression)

### Training

**Phase 1: Supervised Imitation** (Current)
- Train on historical traces
- Predict agent selection and budgets from state
- Validation split with early stopping

**Phase 2: Calibration** (Future)
- Calibrate agent confidence scores
- Use Platt scaling or isotonic regression

**Phase 3: Offline RL** (Future)
- Improve policy using rewards
- Conservative Q-Learning or policy gradient

**Phase 4: Online Learning** (Future)
- Continuous improvement from live feedback
- Canary deployment with safety guardrails

## Configuration

Add to `.env` or `ra9/config.py`:

```python
SMARTNN_ENABLED=false              # Enable/disable Smart NN
SMARTNN_MODEL_PATH=model.pth       # Path to trained model
SMARTNN_CANARY_PERCENTAGE=0.0      # Percentage of traffic (0.0-1.0)
SMARTNN_REWARD_WEIGHT_CORRECTNESS=1.0
SMARTNN_REWARD_WEIGHT_LATENCY=0.5
SMARTNN_REWARD_WEIGHT_COST=0.3
SMARTNN_REWARD_WEIGHT_SAFETY=10.0
SMARTNN_REWARD_WEIGHT_PRIVACY=10.0
SMARTNN_SAFETY_STRICT_MODE=true
```

## Safety

The system includes safety guardrails:
- Validates all actions before execution
- Blocks unsafe choices (e.g., tool exec without consent)
- Enforces budget limits (max depth, max time per agent)
- Falls back to baseline router if validation fails

## Testing

Run unit tests:

```bash
pytest tests/meta/test_state_encoder.py -v
pytest tests/meta/test_action_schema.py -v
```

Run full validation:

```bash
python scripts/validate_smartnn.py --export-data --train --validate
```

## Limitations & Future Work

**Current Limitations:**
- Requires historical training data
- No online learning yet
- Intent embeddings are hash-based (should use actual QCP/LLM)

**Future Improvements:**
- Real intent embeddings from QCP
- APT integration for agent performance stats
- Online RL with bandit updates
- Full calibration model training
- A/B testing framework

## Troubleshooting

**Model not found:**
- Ensure `SMARTNN_MODEL_PATH` points to a valid `.pth` file
- Train a model first using `train_imitation.py`

**Import errors:**
- Install dependencies: `pip install torch pandas scikit-learn pyarrow`
- Note: NumPy compatibility issues may require reinstalling pandas/sklearn

**No predictions:**
- Check canary percentage - if 0.0, Smart NN won't run
- Check logs for validation failures
- Ensure model was trained with matching agent vocabulary

## References

See the full specification in `part-d-council-rebuild.plan.md`.

