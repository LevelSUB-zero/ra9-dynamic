"""
Architecture documentation for Part D Council system
"""

# Part D - Council + Reflective/Trust Engine Architecture

## Overview

Part D implements a comprehensive Council evaluation system with reflective logging and trust management for the RA9 memory system. It provides evidence-aware candidate evaluation, audit trails, and agent trust scoring.

## Core Components

### 1. Council Evaluation Engine (`council.py`)

The main evaluation engine that orchestrates the complete 10-step evaluation flow:

1. **Evidence Verification** - Verifies signatures of evidence objects
2. **Claim Extraction** - Extracts claims from candidate texts using NLP
3. **Evidence Alignment** - Calculates alignment between claims and evidence
4. **Council Agent Evaluation** - Runs multiple evaluator agents in parallel
5. **Vote Aggregation** - Aggregates votes using exact mathematical formulas
6. **Early Exit Check** - Checks for quick approval conditions
7. **Approval Decision** - Determines if candidates should be approved
8. **Repair Loop** - Iteratively improves candidates if not approved
9. **Finalization** - Synthesizes final results
10. **Reflective Logging** - Logs complete audit trail

### 2. Evidence Verification (`evidence.py`)

- **HMAC-SHA256 signature verification** for evidence objects
- **Quarantine mechanism** for untrusted evidence
- **Deterministic verification** for reproducible results

### 3. Claim Extraction (`claim_extractor.py`)

- **spaCy-based NLP pipeline** for named entity recognition
- **Canonicalization** of claims (lowercase, whitespace normalization)
- **Structured output** with subject-predicate-object triples

### 4. Evidence Alignment (`evidence_alignment.py`)

- **Exact match scoring** for entity/numeric equality
- **Contradiction detection** using rule-based NLI
- **Embedding similarity fallback** using sentence transformers
- **Tanh scaling** for normalized alignment scores

### 5. Council Agents (`council_agents.py`, `evaluators/`)

- **BaseCouncilAgent** abstract interface
- **RuleBasedEvaluator** - Deterministic heuristics for unit tests
- **ModelStubEvaluator** - Deterministic model stubs for integration
- **Hybrid approach** combining rule-based and model-based evaluation

### 6. Vote Aggregation (`aggregator.py`)

Implements exact mathematical formulas:

- **Per-axis weighted average**: `axis_score = Σ(W_a * vote.score[axis]) / Σ(W_a)`
- **Base score**: `S_c_base = Σ(w_axis * axis_score) / Σ(w_axis)`
- **Evidence adjustment**: `S_c_ev = S_c_base * (1 + λ * E_c)`
- **Trust adjustment**: `S_c_final = α * S_c_ev + (1-α) * avg_trust`
- **Coherence calculation**: `1 - H(normalized_scores) / log(N)`

### 7. Quick Evaluation (`quick_eval.py`)

- **High-confidence candidate path** for fast approval
- **Rule-based verifiers** (math checker, citation checker)
- **Early exit conditions** with safety checks

### 8. Repair Loop (`repair.py`)

- **Bounded iterations** (max 3 by default)
- **Suggestion classification** (minor_edit, verification_request, memory_fetch, full_regenerate)
- **Safety abort** if safety threshold exceeded
- **Worker rewrite API** integration

### 9. Reflective Logging (`reflective.py`)

- **Complete audit trail** with all inputs and outputs
- **Deterministic replay** capability
- **Model version tracking** for reproducibility
- **Query and export** functionality

### 10. Trust Engine (`trust.py`)

- **Agent contribution calculation**: `asc_i` based on candidate production and vote weight
- **Outcome quality**: `oq = 0.6*verifier + 0.3*evidence_align + 0.1*user_feedback`
- **Trust delta**: `ΔT = η * asc_i * (oq - baseline)` clipped to ±0.05
- **Trust decay** for inactive agents
- **Bounded trust scores** (0.01 to 0.999)

### 11. Capture Detection (`capture_detector.py`)

- **Rolling window analysis** (last 500 jobs)
- **Pearson correlation** calculation between agent vote vectors
- **Sustained correlation detection** over multiple windows
- **Automatic mitigation** (weight reduction, human review requirement)
- **Alert management** with cooldown periods

### 12. Storage Layer (`storage.py`)

- **SQLite-based persistence** for reflective logs, trust data, and alerts
- **Connection pooling** and transaction management
- **Indexing** for efficient queries
- **Data integrity** with foreign key constraints

## Configuration

### Key Parameters

- **Approval Threshold**: 0.80 (minimum score for approval)
- **Coherence Minimum**: 0.5 (minimum coherence for approval)
- **Early Exit Threshold**: 0.86 (score for quick approval)
- **Max Repair Iterations**: 3 (maximum repair loop iterations)
- **Evidence Influence (λ)**: 0.15 (evidence alignment weight)
- **Trust Weight (α)**: 0.75 (trust vs evidence weight)
- **Safety Abort Threshold**: 0.2 (minimum safety score)

### CWM Weights

- **Axis Weights**: factuality (0.3), relevance (0.25), empathy (0.15), safety (0.2), coherence (0.1)
- **Agent Weights**: Configurable per council agent

## API Endpoints

### Council Evaluation
- `POST /council/evaluate` - Full evaluation flow
- `POST /council/quick_eval` - Quick evaluation path

### Reflective Logging
- `GET /reflective/log/{event_id}` - Get log entry
- `POST /reflective/replay/{event_id}` - Replay evaluation
- `GET /reflective/logs` - Query logs with filters

### Trust Management
- `GET /trust/{agent_id}` - Get agent trust info
- `POST /trust/update` - Update trust scores
- `GET /trust/statistics` - Get trust statistics

### Capture Detection
- `GET /alerts` - Get capture alerts
- `POST /alerts/{alert_id}/ack` - Acknowledge alert
- `GET /alerts/statistics` - Get detection statistics

### System Health
- `GET /health` - Health check
- `GET /metrics` - System metrics

## Data Models

### Core Models
- **AgentOutput** - Worker candidate with metadata
- **EvidenceObject** - Signed evidence with verification
- **CouncilVote** - Evaluator vote with scores and suggestions
- **ReflectiveLogEntry** - Complete audit trail entry
- **AgentTrustRow** - Agent trust score and history
- **CaptureAlert** - Capture detection alert

### Evaluation Results
- **EvaluationResult** - Complete evaluation outcome
- **EvaluationStatus** - Status enumeration (COMPLETED, FAILED)

## Security Features

### Evidence Verification
- **HMAC-SHA256 signatures** prevent evidence tampering
- **Quarantine mechanism** isolates untrusted evidence
- **Signature validation** before any evaluation

### Capture Detection
- **Correlation analysis** detects colluding agents
- **Automatic mitigation** reduces agent weights
- **Human review** requirement for flagged agents

### Input Validation
- **Schema validation** for all API inputs
- **Sanitization** of candidate texts
- **Resource limits** prevent DoS attacks

## Performance Characteristics

### Latency Targets
- **P95 < 600ms** for council evaluation
- **P95 < 200ms** for quick evaluation
- **P95 < 100ms** for trust updates

### Throughput
- **10+ concurrent evaluations** supported
- **1000+ evaluations per minute** sustained
- **Horizontal scaling** via stateless design

### Resource Usage
- **Memory**: ~100MB base + 1MB per 1000 evaluations
- **CPU**: Moderate usage during evaluation, low during idle
- **Storage**: ~1KB per evaluation log entry

## Monitoring and Observability

### Metrics Collected
- **Evaluation metrics**: count, approval rate, processing time
- **Trust metrics**: score distributions, update rates
- **Capture metrics**: alert counts, correlation scores
- **System metrics**: memory, CPU, uptime

### Health Checks
- **Component health** status
- **Database connectivity** verification
- **Agent availability** monitoring
- **Performance threshold** alerts

### Logging
- **Structured logging** with correlation IDs
- **Audit trail** for all decisions
- **Error tracking** with stack traces
- **Performance profiling** data

## Testing Strategy

### Test Categories
- **Unit Tests**: Individual component testing
- **Integration Tests**: Multi-component workflows
- **Adversarial Tests**: Security and robustness
- **Performance Tests**: Latency and throughput
- **Replay Tests**: Deterministic reproduction

### Test Coverage
- **>90% code coverage** for core components
- **Deterministic tests** with fixed seeds
- **Edge case handling** for all inputs
- **Error condition** testing

## Deployment Considerations

### Production Readiness
- **Configuration management** via environment variables
- **Database migrations** for schema updates
- **Graceful shutdown** handling
- **Health check endpoints** for load balancers

### Scaling
- **Stateless design** enables horizontal scaling
- **Database connection pooling** for efficiency
- **Caching** for frequently accessed data
- **Load balancing** across multiple instances

### Maintenance
- **Automated backups** of reflective logs
- **Trust decay** for inactive agents
- **Alert cleanup** for old capture alerts
- **Performance monitoring** and alerting

## Future Enhancements

### Planned Features
- **Machine learning** evaluators for improved accuracy
- **Advanced repair** strategies with LLM integration
- **Real-time streaming** of evaluation results
- **Advanced analytics** and reporting

### Research Areas
- **Multi-modal evidence** support (images, audio)
- **Federated learning** for trust updates
- **Causal reasoning** in evaluation
- **Human-AI collaboration** interfaces
