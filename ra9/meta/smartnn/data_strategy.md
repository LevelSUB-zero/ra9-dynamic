# Smart NN Data Quality Strategy

## Problem Statement

As the user correctly identified:
- **System is always evolving** - old patterns may be outdated
- **Lots of errors** - many outcomes are speculative or failed
- **Quality varies** - not all historical data is good training data

Current data quality from your logs:
- **4% approved** (only 4 out of 100 examples)
- **96% speculative** (mostly low-confidence outcomes)
- **0% failed** (but may be marked as speculative)

## Data Quality Filters

### 1. Basic Quality Filters

```python
# Only approved outcomes (highest quality)
quality_filter = DataQualityFilter(
    require_approved=True,
    exclude_failed=True
)

# Accept good speculative outcomes too
quality_filter = DataQualityFilter(
    min_correctness_score=0.6,  # Accept high-quality speculative
    exclude_failed=True
)

# Recency filter (exclude old data)
quality_filter = DataQualityFilter(
    max_age_days=30,  # Only last 30 days
    min_correctness_score=0.5
)
```

### 2. Quality-Aware Scoring

The reward computation now considers:
- **Approved** = 1.0 (highest)
- **Speculative with high coherence (≥0.8) and score (≥0.6)** = 0.8 (good)
- **Speculative with moderate quality** = 0.6 (acceptable)
- **Speculative with low quality** = 0.4-0.2 (low)
- **Failed** = 0.0 (exclude)

This means even speculative outcomes can be valuable if they have:
- High coherence scores
- Reasonable final scores
- Low repair iterations

### 3. Filtering Strategies

#### Strategy A: Conservative (Only Best)
```bash
python -m ra9.meta.smartnn.data_quality \
    --input training_data.jsonl \
    --output training_data_best.jsonl \
    --only-approved \
    --exclude-failed
```
**Use when:** You want only highest quality data (may have very few examples)

#### Strategy B: Balanced (Good + Best)
```bash
python -m ra9.meta.smartnn.data_quality \
    --input training_data.jsonl \
    --output training_data_balanced.jsonl \
    --min-correctness 0.6 \
    --exclude-failed \
    --max-age-days 30
```
**Use when:** You want good quality but need more training data

#### Strategy C: Inclusive (All Valid)
```bash
python -m ra9.meta.smartnn.data_quality \
    --input training_data.jsonl \
    --output training_data_inclusive.jsonl \
    --min-correctness 0.4 \
    --exclude-failed
```
**Use when:** You have limited data and want to include acceptable speculative outcomes

## Age-Based Filtering

**Why:** System evolves, old patterns may be outdated

```python
# Only recent data (last 7 days)
quality_filter = DataQualityFilter(max_age_days=7)

# Only last month
quality_filter = DataQualityFilter(max_age_days=30)

# All data (no age limit)
quality_filter = DataQualityFilter(max_age_days=None)
```

## Negative Examples

Should we include failed/speculative examples?

**Arguments FOR:**
- Model learns what NOT to do
- Better generalization
- Handles edge cases

**Arguments AGAINST:**
- May learn bad patterns
- Reduces signal-to-noise ratio

**Recommendation:** Use in Phase 3 (RL) with negative rewards, exclude from Phase 1 (imitation)

## Recommendations for Your Data

Given your current stats (4% approved, 96% speculative):

### Option 1: Quality-Aware Speculative (Recommended)
```python
# Accept speculative outcomes with high quality
quality_filter = DataQualityFilter(
    min_correctness_score=0.6,  # Accept good speculative (coherence ≥ 0.8, score ≥ 0.6)
    exclude_failed=True,
    max_age_days=30  # Only recent data
)
```

### Option 2: Collect More Approved Data First
- Run system in test mode
- Only export queries that result in approved outcomes
- Build up approved dataset
- Then train with higher quality baseline

### Option 3: Synthetic Data Augmentation
- Generate synthetic queries
- Manually label correct agent selection
- Mix with historical data

## Integration with Export

You can now use quality filters during export:

```python
from ra9.meta.smartnn.data_quality import DataQualityFilter

# Create filter
quality_filter = DataQualityFilter(
    min_correctness_score=0.6,
    exclude_failed=True,
    max_age_days=30
)

# Export with filter
exporter = TrainingDataExporter()
traces = exporter.export_traces(
    limit=5000,
    quality_filter=quality_filter
)
```

## Monitoring Data Quality

Always check quality stats before training:

```python
from ra9.meta.smartnn.data_quality import DataQualityFilter

filter = DataQualityFilter()
stats = filter.get_quality_stats(examples)

print(f"Approved: {stats['approved']} ({stats['approval_rate']*100:.1f}%)")
print(f"Avg correctness: {stats['avg_correctness']:.2f}")
```

**Minimum quality thresholds:**
- For production: ≥70% approved or avg correctness ≥0.8
- For experimentation: ≥30% approved or avg correctness ≥0.6
- Current data: 4% approved (too low - need better filtering or more data)

## Action Items

1. **Immediate:** Use quality-aware speculative filter (min_correctness=0.6)
2. **Short-term:** Collect more approved outcomes
3. **Long-term:** Implement continuous quality monitoring
4. **Future:** Add human feedback labels for better quality assessment

