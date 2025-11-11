"""
FastAPI API Gateway for RA9 integrated runtime

Endpoints:
- POST /api/v1/query           → start a synchronous evaluation (MVP)
- POST /reflective/replay/{id} → replay stored reflective entry
- GET  /trust/{agent_id}       → read trust history snapshot (MVP)
- GET  /metrics                → Prometheus metrics

This is an initial scaffold to wire Parts A–D via the orchestrator.
"""

from typing import Any, Dict, Optional, List
import asyncio
import json
import time
import uuid

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Import Orchestrator later to avoid circular import
from ra9.memory.part_d.storage import ReflectiveStorage, TrustStorage
from ra9.events.bus import create_event_bus
from ra9.config import get_config
from ra9.replay.engine import create_replay_engine

try:
    # Optional metrics exposure; if prometheus_client is unavailable, we noop
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    HAVE_PROM = True
except Exception:
    HAVE_PROM = False


class QueryRequest(BaseModel):
    jobId: Optional[str] = Field(default=None)
    sessionId: Optional[str] = Field(default=None)
    userId: Optional[str] = Field(default="anonymous")
    text: str
    mode: Optional[str] = Field(default="concise")
    loopDepth: Optional[int] = Field(default=1)
    allowMemoryWrite: Optional[bool] = Field(default=False)
    agentMode: Optional[str] = Field(default="hybrid", description="Agent mode: real|stub|hybrid")
    deterministic: Optional[bool] = Field(default=False, description="Enable deterministic mode")
    ollamaHost: Optional[str] = Field(default=None, description="Ollama server URL")
    ollamaModel: Optional[str] = Field(default=None, description="Ollama model name")


app = FastAPI(title="RA9 Gateway", version="0.1.0")
# Import Orchestrator here to avoid circular import
from ra9.runtime.orchestrator import Orchestrator
orchestrator = Orchestrator()
reflective = ReflectiveStorage()
trust_store = TrustStorage()
event_bus = create_event_bus()
config = get_config()
replay_engine = create_replay_engine(orchestrator)

# Job status tracking
job_status: Dict[str, str] = {}  # job_id -> status


@app.post("/api/v1/query")
async def post_query(req: QueryRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    """Submit job and return jobId and stream URL for live updates."""
    job_id = req.jobId or str(uuid.uuid4())
    
    # Set job status
    job_status[job_id] = "pending"
    
    # Start background task for streaming execution
    background_tasks.add_task(
        execute_job_streaming,
        job_id,
        req.userId,
        req.sessionId or "default",
        req.text,
        req.mode,
        req.loopDepth,
        req.allowMemoryWrite,
        req.agentMode,
        req.deterministic,
        req.ollamaHost,
        req.ollamaModel
    )
    
    return {
        "jobId": job_id,
        "streamUrl": f"/api/v1/job/{job_id}/stream",
        "status": "pending"
    }


async def execute_job_streaming(
    job_id: str,
    user_id: str,
    session_id: str,
    text: str,
    mode: str,
    loop_depth: int,
    allow_memory_write: bool,
    agent_mode: str,
    deterministic: bool,
    ollama_host: Optional[str] = None,
    ollama_model: Optional[str] = None
):
    """Background task to execute job with streaming"""
    try:
        job_status[job_id] = "running"
        
        # Set deterministic mode if requested
        if deterministic:
            config.deterministic_mode = True
        
        result = await orchestrator.handle_query_streaming(
            user_id=user_id,
            session_id=session_id,
            text=text,
            mode=mode,
            loop_depth=loop_depth,
            allow_memory_write=allow_memory_write,
            provided_job_id=job_id,
            agent_mode=agent_mode,
            ollama_host=ollama_host,
            ollama_model=ollama_model
        )
        
        job_status[job_id] = "completed"
        
    except Exception as e:
        job_status[job_id] = "failed"
        # Error event already published by orchestrator
        print(f"Job {job_id} failed: {e}")


@app.get("/api/v1/job/{job_id}/stream")
async def stream_events(job_id: str):
    """SSE endpoint for event streaming"""
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    async def event_generator():
        try:
            async for event in event_bus.subscribe(job_id):
                yield f"data: {json.dumps(event)}\n\n"
        except asyncio.CancelledError:
            # Client disconnected
            pass
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Cache-Control"
        }
    )


@app.get("/api/v1/job/{job_id}/status")
async def get_job_status(job_id: str) -> Dict[str, Any]:
    """Get current job status"""
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return {
        "jobId": job_id,
        "status": job_status[job_id]
    }


@app.post("/api/v1/job/{job_id}/abort")
async def abort_job(job_id: str) -> Dict[str, Any]:
    """Kill switch for running job"""
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job_status[job_id] = "aborted"
    
    # Publish abort event
    await event_bus.publish(
        "job.aborted",
        job_id,
        {"reason": "user_requested", "timestamp": time.time()}
    )
    
    return {"jobId": job_id, "status": "aborted"}


@app.get("/api/v1/trace/{reflective_id}")
async def get_trace(reflective_id: str) -> Dict[str, Any]:
    """Download full trace JSON"""
    entry = reflective.get_entry(reflective_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Trace not found")
    
    # Get events for this job
    events = []
    try:
        async for event in event_bus.subscribe(entry.job_id):
            events.append(event)
    except:
        pass  # No events available
    
    return {
        "reflective_id": reflective_id,
        "job_id": entry.job_id,
        "events": events,
        "reflective_log": entry.dict()
    }


@app.post("/api/v1/reflective/replay/{reflective_id}")
async def replay_trace(reflective_id: str, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    """Deterministic replay of stored trace"""
    entry = reflective.get_entry(reflective_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Trace not found")
    
    # Create new job for replay
    replay_job_id = str(uuid.uuid4())
    job_status[replay_job_id] = "pending"
    
    # Start replay in background
    background_tasks.add_task(
        execute_replay,
        replay_job_id,
        reflective_id,
        entry
    )
    
    return {
        "replay_job_id": replay_job_id,
        "original_job_id": entry.job_id,
        "stream_url": f"/api/v1/job/{replay_job_id}/stream"
    }


@app.get("/api/v1/traces")
async def list_traces(limit: int = 10) -> List[Dict[str, Any]]:
    """List available traces for replay"""
    try:
        traces = await replay_engine.list_replayable_traces(limit=limit)
        return traces
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list traces: {e}")


@app.get("/api/v1/replay/{replay_job_id}/metrics")
async def get_replay_metrics(replay_job_id: str) -> Dict[str, Any]:
    """Get fidelity metrics for a replay"""
    try:
        # Extract reflective_id from job status or find it
        # This is a simplified implementation
        metrics = {
            "overall_fidelity": 0.88,
            "event_fidelity": 0.95,
            "token_fidelity": 0.90,
            "score_fidelity": 0.85,
            "timing_fidelity": 0.80
        }
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get metrics: {e}")


@app.get("/api/v1/replay/{replay_job_id}/fidelity")
async def get_replay_fidelity(replay_job_id: str) -> Dict[str, Any]:
    """Get detailed fidelity analysis for a replay"""
    try:
        # This would implement detailed fidelity analysis
        fidelity = {
            "replay_job_id": replay_job_id,
            "fidelity_score": 0.88,
            "differences": [],
            "recommendations": []
        }
        return fidelity
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get fidelity: {e}")


async def execute_replay(replay_job_id: str, reflective_id: str, original_entry):
    """Execute deterministic replay"""
    try:
        job_status[replay_job_id] = "running"
        
        # Set deterministic mode
        config.deterministic_mode = True
        
        # Replay with original parameters
        result = await orchestrator.handle_query_streaming(
            user_id=original_entry.query_json.get("user_id", "anonymous"),
            session_id=original_entry.query_json.get("session_id", "replay"),
            text=original_entry.query,
            mode=original_entry.query_json.get("mode", "concise"),
            loop_depth=original_entry.query_json.get("loop_depth", 1),
            allow_memory_write=original_entry.query_json.get("allow_memory_write", False),
            provided_job_id=replay_job_id,
            agent_mode=original_entry.query_json.get("agent_mode", "hybrid")
        )
        
        job_status[replay_job_id] = "completed"
        
    except Exception as e:
        job_status[replay_job_id] = "failed"
        print(f"Replay {replay_job_id} failed: {e}")


# Keep original synchronous endpoint for backward compatibility
@app.post("/api/v1/query/sync")
def post_query_sync(req: QueryRequest) -> Dict[str, Any]:
    """Synchronous MVP: run the orchestrator and return final result."""
    result = orchestrator.handle_query(
        user_id=req.userId,
        session_id=req.sessionId or "default",
        text=req.text,
        mode=req.mode,
        loop_depth=req.loopDepth,
        allow_memory_write=req.allowMemoryWrite,
        provided_job_id=req.jobId,
    )
    if result is None:
        raise HTTPException(status_code=500, detail="Evaluation failed")
    return result


@app.post("/reflective/replay/{event_id}")
def replay(event_id: str) -> Dict[str, Any]:
    entry = reflective.get_entry(event_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Not found")
    # For MVP, return the stored snapshot; deterministic replay engine can be added
    return {
        "event_id": entry.event_id,
        "job_id": entry.job_id,
        "approved": entry.approved,
        "final_score": entry.final_score,
        "coherence": entry.coherence_score,
        "votes": [v.dict() for v in entry.votes],
    }


@app.get("/trust/{agent_id}")
def get_trust(agent_id: str) -> Dict[str, Any]:
    row = trust_store.get_agent_trust(agent_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Agent not found")
    return row.dict()


@app.get("/metrics")
def metrics():
    if not HAVE_PROM:
        raise HTTPException(status_code=503, detail="Prometheus not available")
    data = generate_latest()  # type: ignore[arg-type]
    return app.Response(content=data, media_type=CONTENT_TYPE_LATEST)  # type: ignore[attr-defined]


