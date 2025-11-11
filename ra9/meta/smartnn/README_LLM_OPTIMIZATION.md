# LLM Generation Optimization Guide

## Speed Improvements

### 1. Model Configuration
- **Default**: `gemini-2.0-flash` (fastest, recommended)
- **Config**: Set in `.env` or environment: `GEMINI_MODEL=gemini-2.0-flash`

### 2. Batch Processing
- Queries generated in batches of 5 (configurable)
- Reduces overhead from individual API calls
- Built-in progress indicators

### 3. Optimized Prompts
- Shorter, clearer prompts
- Fewer tokens = faster generation
- Better structured for consistent output

### 4. Token Limits
- `max_output_tokens: 200` for queries
- `max_output_tokens: 300` for memory context
- Prevents long, slow generations

## Prompt Refinement

### Query Generation
- Uses concrete examples instead of abstract descriptions
- Clear format requirements
- Removes unnecessary instructions

### Memory Context
- Simplified JSON-only output
- Shorter prompts
- Fast fallback for non-memory queries

## Performance Metrics

**Before Optimization:**
- ~2-3 seconds per example
- Inconsistent parsing
- Frequent fallbacks

**After Optimization:**
- ~0.5-1 second per example
- Better consistency
- Reliable parsing

## Usage Tips

1. **Use gemini-2.0-flash** for best speed
2. **Batch size 5-10** balances speed vs API limits
3. **Generate 100+ examples** at once for efficiency
4. **Monitor progress** - shows every 10 examples

## Configuration

```bash
# .env file
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-2.0-flash
LLM_PROVIDER=gemini
```

## Troubleshooting

**Still slow?**
- Check API key is valid
- Verify network connection
- Reduce batch size if hitting rate limits

**Inconsistent output?**
- Prompts are optimized but may need tweaking
- Check generated examples for patterns
- Adjust temperature if needed (default 0.8)

