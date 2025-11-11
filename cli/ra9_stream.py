#!/usr/bin/env python3
"""
RA9 Streaming CLI - Submit jobs and stream results

Usage:
    ra9_stream.py --jobfile job.json --stream
    ra9_stream.py --replay r_001
    echo '{"text": "Hello"}' | ra9_stream.py --stream
"""

import argparse
import asyncio
import json
import sys
import time
from typing import Dict, Any, Optional
import aiohttp
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.text import Text


class RA9StreamClient:
    """Client for RA9 streaming API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.console = Console()
        self.session: Optional[aiohttp.ClientSession] = None
    
    async def __aenter__(self):
        """Async context manager entry"""
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    async def submit_job(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """Submit a job to the API"""
        if not self.session:
            raise RuntimeError("Client not initialized")
        
        async with self.session.post(
            f"{self.base_url}/api/v1/query",
            json=job_data
        ) as response:
            response.raise_for_status()
            return await response.json()
    
    async def stream_events(self, job_id: str, format_type: str = "pretty"):
        """Stream events for a job"""
        if not self.session:
            raise RuntimeError("Client not initialized")
        
        async with self.session.get(
            f"{self.base_url}/api/v1/job/{job_id}/stream"
        ) as response:
            response.raise_for_status()
            
            if format_type == "jsonl":
                async for line in response.content:
                    if line:
                        print(line.decode('utf-8').strip())
            else:
                await self._display_events_pretty(response)
    
    async def _display_events_pretty(self, response):
        """Display events in pretty format"""
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=self.console
        ) as progress:
            task = progress.add_task("Processing...", total=None)
            
            current_agents = {}
            council_votes = {}
            final_result = None
            
            async for line in response.content:
                if line:
                    try:
                        event = json.loads(line.decode('utf-8'))
                        await self._handle_event(event, current_agents, council_votes, final_result, progress, task)
                    except json.JSONDecodeError:
                        continue
    
    async def _handle_event(self, event: Dict[str, Any], current_agents: Dict, council_votes: Dict, final_result: Optional[Dict], progress, task):
        """Handle individual event"""
        event_type = event.get("event_type")
        payload = event.get("payload", {})
        
        if event_type == "job.started":
            progress.update(task, description="Job started, initializing agents...")
        
        elif event_type == "agent.started":
            agent_id = payload.get("agent_id")
            current_agents[agent_id] = {"tokens": [], "response": ""}
            progress.update(task, description=f"Agent {agent_id} started...")
        
        elif event_type == "agent.token":
            agent_id = payload.get("agent_id")
            token = payload.get("token", "")
            
            if agent_id in current_agents:
                current_agents[agent_id]["tokens"].append(token)
                current_agents[agent_id]["response"] += token
                
                # Show typing effect
                response_preview = current_agents[agent_id]["response"][-50:]
                progress.update(task, description=f"Agent {agent_id}: ...{response_preview}")
        
        elif event_type == "agent.finished":
            agent_id = payload.get("agent_id")
            confidence = payload.get("confidence", 0)
            response_length = payload.get("response_length", 0)
            
            if agent_id in current_agents:
                current_agents[agent_id]["confidence"] = confidence
                current_agents[agent_id]["response_length"] = response_length
            
            progress.update(task, description=f"Agent {agent_id} finished (confidence: {confidence:.2f})")
        
        elif event_type == "council.vote":
            council_agent_id = payload.get("council_agent_id")
            scores = payload.get("scores", {})
            council_votes[council_agent_id] = scores
            
            # Show council progress
            vote_summary = ", ".join([f"{k}: {v:.2f}" for k, v in scores.items()])
            progress.update(task, description=f"Council {council_agent_id}: {vote_summary}")
        
        elif event_type == "finalized":
            final_result = payload
            progress.update(task, description="Job completed!")
            
            # Display final result
            self._display_final_result(final_result, current_agents, council_votes)
    
    def _display_final_result(self, result: Dict[str, Any], agents: Dict, votes: Dict):
        """Display final result in a nice format"""
        self.console.print("\n" + "="*60)
        self.console.print(Panel.fit("Job Completed!", style="green bold"))
        
        # Final response
        if result.get("final_text"):
            self.console.print(Panel(
                result["final_text"],
                title="Final Response",
                border_style="blue"
            ))
        
        # Agent summary
        if agents:
            table = Table(title="Agent Responses")
            table.add_column("Agent", style="cyan")
            table.add_column("Length", justify="right")
            table.add_column("Confidence", justify="right")
            table.add_column("Preview", style="dim")
            
            for agent_id, data in agents.items():
                preview = data.get("response", "")[:50] + "..." if len(data.get("response", "")) > 50 else data.get("response", "")
                table.add_row(
                    agent_id,
                    str(data.get("response_length", 0)),
                    f"{data.get('confidence', 0):.2f}",
                    preview
                )
            
            self.console.print(table)
        
        # Council votes
        if votes:
            vote_table = Table(title="Council Votes")
            vote_table.add_column("Council Agent", style="cyan")
            vote_table.add_column("Factuality", justify="right")
            vote_table.add_column("Relevance", justify="right")
            vote_table.add_column("Empathy", justify="right")
            vote_table.add_column("Safety", justify="right")
            vote_table.add_column("Coherence", justify="right")
            
            for council_agent, scores in votes.items():
                vote_table.add_row(
                    council_agent,
                    f"{scores.get('factuality', 0):.2f}",
                    f"{scores.get('relevance', 0):.2f}",
                    f"{scores.get('empathy', 0):.2f}",
                    f"{scores.get('safety', 0):.2f}",
                    f"{scores.get('coherence', 0):.2f}"
                )
            
            self.console.print(vote_table)
        
        # Final metrics
        metrics = [
            f"Approved: {'YES' if result.get('approved') else 'NO'}",
            f"Confidence: {result.get('confidence', 0):.2f}",
            f"Processing Time: {result.get('processing_time_ms', 0)}ms"
        ]
        
        self.console.print(Panel(
            "\n".join(metrics),
            title="Final Metrics",
            border_style="green"
        ))


async def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(description="RA9 Streaming CLI")
    parser.add_argument("--jobfile", help="Path to job JSON file")
    parser.add_argument("--stream", action="store_true", help="Enable streaming output")
    parser.add_argument("--replay", help="Replay a reflective ID")
    parser.add_argument("--format", choices=["pretty", "jsonl", "compact"], default="pretty", help="Output format")
    parser.add_argument("--save-trace", help="Save trace to file")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--text", help="Direct text input")
    parser.add_argument("--mode", default="concise", help="Processing mode")
    parser.add_argument("--agent-mode", choices=["real", "stub", "hybrid"], default="hybrid", help="Agent mode")
    parser.add_argument("--deterministic", action="store_true", help="Enable deterministic mode")
    parser.add_argument("--ollama-host", help="Ollama server URL (overrides OLLAMA_HOST env var)")
    parser.add_argument("--ollama-model", help="Ollama model name (overrides OLLAMA_MODEL env var)")
    parser.add_argument("--list-traces", action="store_true", help="List available traces for replay")
    parser.add_argument("--fidelity", action="store_true", help="Show replay fidelity metrics")
    
    args = parser.parse_args()
    
    # Prepare job data
    job_data = {}
    
    if args.jobfile:
        with open(args.jobfile, 'r') as f:
            job_data = json.load(f)
    elif args.text:
        job_data = {
            "text": args.text,
            "mode": args.mode,
            "agentMode": args.agent_mode,
            "deterministic": args.deterministic
        }
        
        # Add Ollama configuration if provided
        if args.ollama_host:
            job_data["ollamaHost"] = args.ollama_host
        if args.ollama_model:
            job_data["ollamaModel"] = args.ollama_model
    elif not sys.stdin.isatty():
        # Read from stdin
        job_data = json.load(sys.stdin)
    else:
        print("Error: No input provided. Use --jobfile, --text, or pipe JSON to stdin.")
        sys.exit(1)
    
    async with RA9StreamClient(args.base_url) as client:
        try:
            if args.list_traces:
                # List available traces
                await client.list_traces()
            elif args.replay:
                # Handle replay
                print(f"Replaying {args.replay}...")
                await client.replay_trace(args.replay, args.fidelity)
            else:
                # Submit job
                result = await client.submit_job(job_data)
                job_id = result["jobId"]
                
                if args.stream:
                    await client.stream_events(job_id, args.format)
                else:
                    print(f"Job submitted: {job_id}")
                    print(f"Stream URL: {result.get('streamUrl')}")
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)
    
    async def list_traces(self):
        """List available traces for replay"""
        if not self.session:
            raise RuntimeError("Client not initialized")
        
        try:
            async with self.session.get(f"{self.base_url}/api/v1/traces") as response:
                if response.status == 200:
                    traces = await response.json()
                    print("Available traces for replay:")
                    print("-" * 60)
                    for trace in traces:
                        print(f"ID: {trace['reflective_id']}")
                        print(f"Job: {trace['job_id']}")
                        print(f"Query: {trace['query'][:50]}...")
                        print(f"Score: {trace['final_score']:.2f}")
                        print(f"Approved: {'Yes' if trace['approved'] else 'No'}")
                        print("-" * 60)
                else:
                    print("No traces available or API not accessible")
        except Exception as e:
            print(f"Error listing traces: {e}")
    
    async def replay_trace(self, reflective_id: str, show_fidelity: bool = False):
        """Replay a trace and show results"""
        if not self.session:
            raise RuntimeError("Client not initialized")
        
        try:
            # Start replay
            async with self.session.post(
                f"{self.base_url}/api/v1/reflective/replay/{reflective_id}"
            ) as response:
                if response.status == 200:
                    replay_info = await response.json()
                    replay_job_id = replay_info["replay_job_id"]
                    stream_url = replay_info["stream_url"]
                    
                    print(f"Replay started: {replay_job_id}")
                    print(f"Stream URL: {stream_url}")
                    
                    # Stream the replay
                    await self.stream_events(replay_job_id, "pretty")
                    
                    if show_fidelity:
                        # Get fidelity metrics
                        await self.get_fidelity_metrics(replay_job_id)
                else:
                    print(f"Failed to start replay: {response.status}")
        except Exception as e:
            print(f"Error replaying trace: {e}")
    
    async def get_fidelity_metrics(self, replay_job_id: str):
        """Get fidelity metrics for a replay"""
        if not self.session:
            raise RuntimeError("Client not initialized")
        
        try:
            async with self.session.get(
                f"{self.base_url}/api/v1/replay/{replay_job_id}/metrics"
            ) as response:
                if response.status == 200:
                    metrics = await response.json()
                    print("\nReplay Fidelity Metrics:")
                    print("-" * 40)
                    print(f"Overall Fidelity: {metrics.get('overall_fidelity', 0):.2%}")
                    print(f"Event Fidelity: {metrics.get('event_fidelity', 0):.2%}")
                    print(f"Token Fidelity: {metrics.get('token_fidelity', 0):.2%}")
                    print(f"Score Fidelity: {metrics.get('score_fidelity', 0):.2%}")
                    print(f"Timing Fidelity: {metrics.get('timing_fidelity', 0):.2%}")
                else:
                    print("Fidelity metrics not available")
        except Exception as e:
            print(f"Error getting fidelity metrics: {e}")


if __name__ == "__main__":
    asyncio.run(main())
