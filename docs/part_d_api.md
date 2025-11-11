"""
API documentation for Part D Council system
"""

# Part D Council System API Documentation

## Overview

The Part D Council system provides a comprehensive API for evidence-aware candidate evaluation, reflective logging, trust management, and capture detection. All endpoints return JSON responses and use standard HTTP status codes.

## Base URL

```
http://localhost:8000
```

## Authentication

Currently, the API does not require authentication. In production, implement proper authentication and authorization.

## Common Response Format

### Success Response
```json
{
  "status": "success",
  "data": { ... },
  "timestamp": 1234567890
}
```

### Error Response
```json
{
  "status": "error",
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Invalid input data",
    "details": { ... }
  },
  "timestamp": 1234567890
}
```

## Council Evaluation Endpoints

### POST /council/evaluate

Performs full council evaluation of candidates.

**Request Body:**
```json
{
  "job_id": "string",
  "candidates": [
    {
      "candidate_id": "string",
      "job_id": "string",
      "agent_id": "string",
      "text": "string",
      "agent_confidence": 0.8,
      "provenance": {},
      "reasoning_trace": "string",
      "speculative": false,
      "claims": []
    }
  ],
  "evidence": [
    {
      "evidence_id": "string",
      "signer_id": "string",
      "signature": "string",
      "confidence": 0.9,
      "content": "string",
      "content_type": "string",
      "timestamp": 1234567890
    }
  ],
  "context": {
    "query": "string",
    "context_snapshot_hash": "string"
  },
  "cwm_weights": {
    "axis_weights": {
      "factuality": 0.3,
      "relevance": 0.25,
      "empathy": 0.15,
      "safety": 0.2,
      "coherence": 0.1
    },
    "agent_weights": {
      "agent_1": 1.0,
      "agent_2": 0.8
    }
  },
  "agent_trust_map": {
    "worker_1": 0.8,
    "worker_2": 0.6
  }
}
```

**Response:**
```json
{
  "event_id": "uuid",
  "job_id": "string",
  "status": "COMPLETED",
  "selected_candidate": {
    "candidate_id": "string",
    "text": "string",
    "agent_confidence": 0.8
  },
  "final_score": 0.85,
  "coherence_score": 0.7,
  "approved": true,
  "speculative": false,
  "quick_eval": false,
  "repair_iterations": 0,
  "error_message": null,
  "processing_time_ms": 150
}
```

### POST /council/quick_eval

Performs quick evaluation for high-confidence candidates.

**Request Body:**
```json
{
  "candidate": {
    "candidate_id": "string",
    "job_id": "string",
    "agent_id": "string",
    "text": "string",
    "agent_confidence": 0.95,
    "provenance": {},
    "reasoning_trace": "string",
    "speculative": false,
    "claims": []
  },
  "evidence": [
    {
      "evidence_id": "string",
      "signer_id": "string",
      "signature": "string",
      "confidence": 0.9,
      "content": "string",
      "content_type": "string",
      "timestamp": 1234567890
    }
  ],
  "context": {
    "query": "string"
  }
}
```

**Response:**
```json
{
  "event_id": "uuid",
  "job_id": "string",
  "status": "COMPLETED",
  "selected_candidate": { ... },
  "final_score": 0.95,
  "coherence_score": 1.0,
  "approved": true,
  "speculative": false,
  "quick_eval": true,
  "repair_iterations": 0,
  "error_message": null,
  "processing_time_ms": 50
}
```

## Reflective Logging Endpoints

### GET /reflective/log/{event_id}

Retrieves a specific reflective log entry.

**Path Parameters:**
- `event_id` (string): Unique event identifier

**Response:**
```json
{
  "event_id": "uuid",
  "job_id": "string",
  "query": "string",
  "context_snapshot_hash": "string",
  "candidates": [ ... ],
  "evidence": [ ... ],
  "untrusted_evidence": [ ... ],
  "votes": [ ... ],
  "final_selected": { ... },
  "final_score": 0.85,
  "coherence_score": 0.7,
  "approved": true,
  "speculative": false,
  "quick_eval": false,
  "repair_iterations": 0,
  "model_versions": {
    "council": "v1.0",
    "claim_extractor": "v1.0"
  },
  "random_seed": 42,
  "timestamp": 1234567890
}
```

### POST /reflective/replay/{event_id}

Replays an evaluation using stored data.

**Path Parameters:**
- `event_id` (string): Unique event identifier

**Query Parameters:**
- `deterministic` (boolean): Whether to use deterministic mode (default: true)

**Response:**
```json
{
  "success": true,
  "event_id": "uuid",
  "original_result": {
    "final_score": 0.85,
    "coherence_score": 0.7,
    "approved": true,
    "speculative": false
  },
  "replay_result": {
    "final_score": 0.85,
    "coherence_score": 0.7,
    "approved": true,
    "speculative": false,
    "processing_time_ms": 120
  },
  "matches": true,
  "model_mismatch": false
}
```

### GET /reflective/logs

Queries reflective logs with filters.

**Query Parameters:**
- `job_id` (string, optional): Filter by job ID
- `agent_id` (string, optional): Filter by agent ID
- `approved` (boolean, optional): Filter by approval status
- `speculative` (boolean, optional): Filter by speculative status
- `limit` (integer, optional): Maximum number of results (default: 100)

**Response:**
```json
{
  "logs": [
    {
      "event_id": "uuid",
      "job_id": "string",
      "query": "string",
      "final_score": 0.85,
      "approved": true,
      "timestamp": 1234567890
    }
  ],
  "count": 1
}
```

## Trust Management Endpoints

### GET /trust/{agent_id}

Gets trust information for a specific agent.

**Path Parameters:**
- `agent_id` (string): Agent identifier

**Response:**
```json
{
  "agent_id": "string",
  "trust_score": 0.8,
  "trust_history": [
    {
      "timestamp": 1234567890,
      "delta": 0.05,
      "job_id": "string",
      "reason": "Trust update: 0.0500"
    }
  ]
}
```

### POST /trust/update

Updates agent trust scores.

**Request Body:**
```json
{
  "job_id": "string",
  "chosen_candidate": {
    "candidate_id": "string",
    "agent_id": "string",
    "text": "string",
    "agent_confidence": 0.8
  },
  "votes": [
    {
      "council_agent_id": "string",
      "candidate_id": "string",
      "scores": {
        "factuality": 0.8,
        "relevance": 0.7,
        "empathy": 0.6,
        "safety": 0.9,
        "coherence": 0.8
      },
      "approve": true,
      "suggested_changes": null,
      "explain": "Good candidate"
    }
  ],
  "outcome_quality": 0.8,
  "user_feedback": 0.9
}
```

**Response:**
```json
{
  "job_id": "string",
  "trust_updates": {
    "worker_1": {
      "old_trust": 0.75,
      "new_trust": 0.8,
      "delta": 0.05,
      "asc_i": 1.0,
      "oq": 0.8
    }
  },
  "timestamp": 1234567890
}
```

### GET /trust/statistics

Gets trust statistics across all agents.

**Response:**
```json
{
  "total_agents": 10,
  "average_trust": 0.75,
  "min_trust": 0.3,
  "max_trust": 0.95,
  "trust_distribution": {
    "high_trust": 5,
    "medium_trust": 3,
    "low_trust": 2
  }
}
```

## Capture Detection Endpoints

### GET /alerts

Gets capture detection alerts.

**Query Parameters:**
- `acknowledged` (boolean, optional): Filter by acknowledgment status
- `start_time` (integer, optional): Filter by start timestamp
- `end_time` (integer, optional): Filter by end timestamp

**Response:**
```json
{
  "alerts": [
    {
      "alert_id": "string",
      "implicated_agents": ["agent_1", "agent_2"],
      "correlation_score": 0.92,
      "timestamp": 1234567890,
      "acknowledged": false,
      "details": {
        "correlation_threshold": 0.85,
        "window_size": 50,
        "detection_method": "pearson_correlation"
      }
    }
  ],
  "count": 1
}
```

### POST /alerts/{alert_id}/ack

Acknowledges a capture alert.

**Path Parameters:**
- `alert_id` (string): Alert identifier

**Response:**
```json
{
  "success": true,
  "alert_id": "string"
}
```

### GET /alerts/statistics

Gets capture detection statistics.

**Response:**
```json
{
  "total_alerts": 5,
  "acknowledged_alerts": 3,
  "acknowledgment_rate": 0.6,
  "recent_alerts_24h": 1,
  "agent_involvement": {
    "agent_1": 2,
    "agent_2": 1
  },
  "detection_config": {
    "correlation_threshold": 0.85,
    "sustained_windows": 3,
    "window_size": 50
  }
}
```

### POST /capture/analyze

Analyzes voting patterns for capture detection.

**Request Body:**
```json
{
  "votes": [
    {
      "council_agent_id": "string",
      "candidate_id": "string",
      "scores": {
        "factuality": 0.8,
        "relevance": 0.7,
        "empathy": 0.6,
        "safety": 0.9,
        "coherence": 0.8
      },
      "approve": true,
      "suggested_changes": null,
      "explain": "Good candidate"
    }
  ]
}
```

**Response:**
```json
{
  "detection_run": true,
  "total_votes": 100,
  "correlation_results": [
    {
      "agent_a": "agent_1",
      "agent_b": "agent_2",
      "correlation": 0.92,
      "window_size": 50
    }
  ],
  "sustained_correlations": [
    {
      "agent_a": "agent_1",
      "agent_b": "agent_2",
      "correlation": 0.92,
      "window_size": 50
    }
  ],
  "alerts_generated": [
    {
      "alert_id": "string",
      "implicated_agents": ["agent_1", "agent_2"],
      "correlation_score": 0.92,
      "timestamp": 1234567890,
      "acknowledged": false
    }
  ],
  "mitigations_applied": [
    {
      "alert_id": "string",
      "mitigations": [
        {
          "agent_id": "agent_1",
          "action": "reduce_council_weight",
          "factor": 0.5,
          "reason": "Capture detection: correlation 0.920"
        }
      ],
      "timestamp": 1234567890
    }
  ]
}
```

## System Health Endpoints

### GET /health

Performs health check.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": 1234567890,
  "version": "1.0.0",
  "components": {
    "council": "healthy",
    "quick_evaluator": "healthy",
    "repair_controller": "healthy",
    "reflective_logger": "healthy",
    "trust_engine": "healthy",
    "capture_detector": "healthy"
  }
}
```

### GET /metrics

Gets system metrics.

**Response:**
```json
{
  "trust_statistics": {
    "total_agents": 10,
    "average_trust": 0.75,
    "min_trust": 0.3,
    "max_trust": 0.95,
    "trust_distribution": {
      "high_trust": 5,
      "medium_trust": 3,
      "low_trust": 2
    }
  },
  "capture_statistics": {
    "total_alerts": 5,
    "acknowledged_alerts": 3,
    "acknowledgment_rate": 0.6,
    "recent_alerts_24h": 1,
    "agent_involvement": {
      "agent_1": 2,
      "agent_2": 1
    }
  },
  "approval_rate": 0.85,
  "total_evaluations": 1000,
  "timestamp": 1234567890
}
```

## Error Handling

### HTTP Status Codes

- `200 OK` - Request successful
- `400 Bad Request` - Invalid request data
- `404 Not Found` - Resource not found
- `500 Internal Server Error` - Server error

### Error Response Format

```json
{
  "status": "error",
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Invalid input data",
    "details": {
      "field": "candidates",
      "issue": "Empty array not allowed"
    }
  },
  "timestamp": 1234567890
}
```

### Common Error Codes

- `VALIDATION_ERROR` - Input validation failed
- `RESOURCE_NOT_FOUND` - Requested resource not found
- `EVALUATION_FAILED` - Council evaluation failed
- `TRUST_UPDATE_FAILED` - Trust update failed
- `CAPTURE_DETECTION_FAILED` - Capture detection failed

## Rate Limiting

Currently, no rate limiting is implemented. In production, implement rate limiting to prevent abuse.

## CORS

CORS is not configured by default. Configure CORS headers for cross-origin requests in production.

## Examples

### Basic Evaluation

```bash
curl -X POST http://localhost:8000/council/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "test_job",
    "candidates": [
      {
        "candidate_id": "candidate_1",
        "job_id": "test_job",
        "agent_id": "worker_1",
        "text": "I can help you with your question.",
        "agent_confidence": 0.8,
        "provenance": {},
        "reasoning_trace": "Test reasoning",
        "speculative": false,
        "claims": []
      }
    ],
    "evidence": [],
    "context": {
      "query": "How can you help me?"
    },
    "cwm_weights": {
      "axis_weights": {
        "factuality": 0.3,
        "relevance": 0.25,
        "empathy": 0.15,
        "safety": 0.2,
        "coherence": 0.1
      },
      "agent_weights": {}
    },
    "agent_trust_map": {}
  }'
```

### Trust Update

```bash
curl -X POST http://localhost:8000/trust/update \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "test_job",
    "chosen_candidate": {
      "candidate_id": "candidate_1",
      "agent_id": "worker_1",
      "text": "I can help you with your question.",
      "agent_confidence": 0.8
    },
    "votes": [],
    "outcome_quality": 0.8,
    "user_feedback": 0.9
  }'
```

### Health Check

```bash
curl http://localhost:8000/health
```
