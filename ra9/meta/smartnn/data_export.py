"""
Training Data Exporter for Smart NN

Exports historical RA9 traces from reflective_logs for training the Smart NN model.
Extracts state features, historical actions, and computes reward proxies.
"""

import json
import sqlite3
from typing import List, Dict, Any, Optional
from pathlib import Path

# Optional pandas import (for Parquet export)
# Import only when needed to avoid numpy compatibility issues
PANDAS_AVAILABLE = None  # Lazy check

from ra9.memory.part_d.storage import StorageManager
from ra9.memory.part_d.models import ReflectiveLogEntry
from .state_encoder import StateEncoder
from .action_schema import Action, ActionEncoder
from .data_quality import DataQualityFilter, DataCleaner
from .ccv import CCVBuffer


class TrainingDataExporter:
    """Exports training data from reflective logs"""
    
    def __init__(self, storage_manager: Optional[StorageManager] = None,
                 agent_vocab: Optional[List[str]] = None):
        """
        Args:
            storage_manager: Storage manager instance
            agent_vocab: List of all possible agent IDs (for action encoding)
        """
        self.storage = storage_manager or StorageManager()
        self.state_encoder = StateEncoder()
        self.agent_vocab = agent_vocab or self._get_default_agent_vocab()
        self.action_encoder = ActionEncoder(
            agent_vocab=self.agent_vocab,
            max_depth=5,
            max_time_budget=10000
        )
    
    def _get_default_agent_vocab(self) -> List[str]:
        """Get default agent vocabulary"""
        return ["logic_v1", "creative_v1", "emotion_v1", "strategy_v1", 
                "verifier_v1", "math_v1"]
    
    def export_traces(self,
                     limit: Optional[int] = None,
                     since_timestamp: Optional[int] = None,
                     job_id_filter: Optional[str] = None,
                     quality_filter: Optional[DataQualityFilter] = None) -> List[Dict[str, Any]]:
        """
        Export traces from reflective logs
        
        Args:
            limit: Maximum number of traces to export
            since_timestamp: Only export traces since this timestamp
            job_id_filter: Optional job ID filter
            
        Returns:
            List of training examples, each with:
            - state: feature vector
            - action: encoded action vector (or None if not available)
            - reward: computed reward components
            - metadata: job_id, event_id, etc.
        """
        # Query reflective logs
        conn = self.storage._get_connection()
        
        query = "SELECT * FROM reflective_logs WHERE 1=1"
        params = []
        
        if since_timestamp:
            query += " AND timestamp >= ?"
            params.append(since_timestamp)
        
        if job_id_filter:
            query += " AND job_id = ?"
            params.append(job_id_filter)
        
        query += " ORDER BY timestamp DESC"
        
        if limit:
            query += " LIMIT ?"
            params.append(limit)
        
        cursor = conn.execute(query, params)
        rows = cursor.fetchall()
        
        training_examples = []
        seen_keys = set()  # For simple dedup
        ccv = CCVBuffer(maxlen=5, embedding_dim=self.state_encoder.intent_embedding_dim)
        
        for row in rows:
            try:
                # Convert sqlite3.Row to dict for easier access
                row_dict = dict(row)
                example = self._process_log_entry(row_dict, ccv)
                if example:
                    # Simple semantic-ish dedup: normalize query + agent_list signature
                    meta = example.get("metadata", {})
                    key = f"{meta.get('query','').lower().strip()}|{','.join(sorted(meta.get('agent_list', [])))}"
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    training_examples.append(example)
            except Exception as e:
                event_id = dict(row).get('event_id', 'unknown') if isinstance(row, sqlite3.Row) else row.get('event_id', 'unknown')
                print(f"Warning: Failed to process log entry {event_id}: {e}")
                continue
        
        # Clean and validate examples
        cleaned, errors = DataCleaner.clean_examples(training_examples)
        if errors:
            print(f"⚠️  Removed {len(errors)} invalid examples")
            for error in errors[:5]:  # Show first 5
                print(f"  - {error}")
        
        # Apply quality filter if provided
        if quality_filter:
            filtered = quality_filter.filter_examples(cleaned)
            stats = quality_filter.get_quality_stats(filtered)
            print(f"📊 Quality filter stats: {stats['approved']}/{stats['total']} approved ({stats['approval_rate']*100:.1f}%)")
            return filtered
        
        return cleaned
    
    def _process_log_entry(self, row: Dict[str, Any], ccv: CCVBuffer) -> Optional[Dict[str, Any]]:
        """Process a single log entry into training example"""
        # Parse candidates to extract agent list
        candidates_json = row['candidates']
        try:
            candidates_data = json.loads(candidates_json)
            agent_list = [c.get('agent_id', 'unknown') for c in candidates_data if 'agent_id' in c]
        except Exception:
            agent_list = []
        
        # Extract historical action (if available)
        smartnn_plan_json = row.get('smartnn_plan_json')
        historical_action = None
        
        if smartnn_plan_json:
            try:
                plan_data = json.loads(smartnn_plan_json)
                historical_action = Action.from_dict(plan_data)
            except Exception:
                pass
        
        # If no historical action, infer from candidates
        if not historical_action and agent_list:
            # Infer action from log entry
            historical_action = self._infer_action_from_log(row, agent_list)
        
        # Encode state
        query = row['query']
        context_snapshot = json.loads(row.get('context_snapshot', '{}'))
        
        # Extract mode from query_json if available
        query_json = json.loads(row.get('query_json', '{}'))
        mode = query_json.get('mode', 'concise')
        
        # Push intent embedding into CCV and inject CCV features into context
        intent_probe = self.state_encoder._generate_intent_embedding(query)
        ccv.add(intent_probe)
        context_snapshot["ccv_features"] = ccv.to_vector()
        
        state_vector = self.state_encoder.encode(
            query=query,
            context=context_snapshot,
            mode=mode
        )
        
        # Encode action (if available)
        action_vector = None
        if historical_action:
            action_vector = self.action_encoder.encode(historical_action).tolist()
        
        # Compute reward components
        reward_components = self._compute_reward_components(row)
        
        return {
            "state": state_vector.tolist(),
            "action": action_vector,
            "reward": reward_components,
            "metadata": {
                "event_id": row['event_id'],
                "job_id": row['job_id'],
                "timestamp": row['timestamp'],
                "query": query[:100],  # Truncate for storage
                "agent_list": agent_list,
                "cognitive_purpose": self._infer_cognitive_purpose(row)
            }
        }

    def _infer_cognitive_purpose(self, row: Dict[str, Any]) -> str:
        """Tag sample with cognitive purpose for downstream stratified sampling."""
        try:
            qj = json.loads(row.get('query_json', '{}'))
        except Exception:
            qj = {}

        if row.get('quick_eval', False):
            return "council_quick_eval"
        if row.get('approved', False):
            return "approved_routing"
        if row.get('speculative', False):
            return "speculative_review"
        if qj.get('allowMemoryWrite'):
            return "memory_write"
        if row.get('repair_iterations', 0) > 0:
            return "repair_loop"
        return "general_routing"
    
    def _infer_action_from_log(self, row, agent_list: List[str]) -> Action:
        """Infer action from log entry when Smart NN plan not available"""
        # Infer depth from repair_iterations
        depth_budget = max(1, row.get('repair_iterations', 0) + 1)
        
        # Default time budgets (equal allocation)
        time_budgets = {agent: 5000 for agent in agent_list}  # 5s default
        
        # Early exit bias: negative if quick_eval, neutral otherwise
        early_exit_bias = -0.1 if row.get('quick_eval', False) else 0.0
        
        return Action(
            agent_list=agent_list,
            depth_budget=depth_budget,
            time_budgets=time_budgets,
            early_exit_threshold_bias=early_exit_bias,
            do_memory_fetch=True,  # Assume memory fetch if candidates exist
            require_council=not row.get('quick_eval', False),
            exploration_noise=0.0
        )
    
    def _compute_reward_components(self, row) -> Dict[str, float]:
        """Compute reward components from log entry with quality-aware scoring"""
        approved = bool(row.get('approved', False))
        speculative = bool(row.get('speculative', False))
        final_score = row.get('final_score', 0.0)
        coherence_score = row.get('coherence_score', 0.0)
        repair_iterations = row.get('repair_iterations', 0)
        quick_eval = bool(row.get('quick_eval', False))
        
        # Quality-aware correctness scoring:
        # - Approved: 1.0 (highest quality)
        # - Speculative with high scores: Can still be valuable (0.6-0.8)
        # - Speculative with low scores: Lower quality (0.3-0.5)
        # - Failed/error: 0.0 (lowest quality)
        
        if approved:
            # Approved = highest quality
            correctness_score = 1.0
        elif speculative:
            # Speculative outcomes: Quality depends on scores
            # High coherence + reasonable final_score = good speculative outcome
            if coherence_score >= 0.8 and final_score >= 0.6:
                correctness_score = 0.8  # Good speculative
            elif coherence_score >= 0.7 and final_score >= 0.5:
                correctness_score = 0.6  # Acceptable speculative
            elif coherence_score >= 0.5:
                correctness_score = 0.4  # Low-quality speculative
            else:
                correctness_score = 0.2  # Very low quality
        else:
            # Failed or error
            correctness_score = 0.0
        
        # Penalize repair iterations (indicates struggles)
        repair_penalty = min(repair_iterations * 0.1, 0.3)
        
        # Quick eval penalty (might indicate shortcuts)
        quick_eval_penalty = 0.1 if quick_eval else 0.0
        
        # Use final_score and coherence as quality indicators
        # Normalize correctness_score based on actual performance metrics
        quality_adjusted_correctness = correctness_score * (0.7 + 0.3 * coherence_score)
        
        # Latency penalty: Extract from processing time if available
        # For now, use placeholder
        latency_penalty = 0.5  # Placeholder
        
        # Token cost penalty: placeholder
        token_cost_penalty = 0.3  # Placeholder
        
        # Safety penalty: 0 if no safety flags
        safety_penalty = 0.0
        
        # Privacy penalty: 0 if no privacy violations
        privacy_penalty = 0.0
        
        # Total reward with quality adjustments
        total_reward = (
            quality_adjusted_correctness * 1.0 - 
            repair_penalty -
            quick_eval_penalty -
            latency_penalty * 0.5 - 
            token_cost_penalty * 0.3 - 
            safety_penalty * 10.0 - 
            privacy_penalty * 10.0
        )
        
        return {
            "correctness_score": quality_adjusted_correctness,
            "raw_correctness": correctness_score,  # Keep original for filtering
            "coherence_score": coherence_score,
            "final_score": final_score,
            "repair_penalty": repair_penalty,
            "quick_eval_penalty": quick_eval_penalty,
            "latency_penalty": latency_penalty,
            "token_cost_penalty": token_cost_penalty,
            "safety_penalty": safety_penalty,
            "privacy_penalty": privacy_penalty,
            "total_reward": total_reward,
            "approved": approved,
            "speculative": speculative
        }
    
    def export_to_parquet(self, output_path: str, quality_filter: Optional[DataQualityFilter] = None, **export_kwargs) -> None:
        """Export traces to Parquet file"""
        # Lazy import to avoid numpy compatibility issues
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas and pyarrow are required for Parquet export. Install with: pip install pandas pyarrow")
        
        traces = self.export_traces(**export_kwargs)
        
        # Convert to DataFrame
        df_data = []
        for trace in traces:
            row = {
                "state": json.dumps(trace["state"]),
                "action": json.dumps(trace["action"]) if trace["action"] else None,
                "reward_total": trace["reward"]["total_reward"],
                "reward_correctness": trace["reward"]["correctness_score"],
                "reward_latency": trace["reward"]["latency_penalty"],
                "reward_cost": trace["reward"]["token_cost_penalty"],
                "reward_safety": trace["reward"]["safety_penalty"],
                "reward_privacy": trace["reward"]["privacy_penalty"],
                "event_id": trace["metadata"]["event_id"],
                "job_id": trace["metadata"]["job_id"],
                "timestamp": trace["metadata"]["timestamp"],
                "query": trace["metadata"]["query"]
            }
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df.to_parquet(output_path, index=False)
        print(f"Exported {len(df)} traces to {output_path}")
    
    def export_to_jsonl(self, output_path: str, quality_filter: Optional[DataQualityFilter] = None, **export_kwargs) -> None:
        """Export traces to JSONL file"""
        traces = self.export_traces(quality_filter=quality_filter, **export_kwargs)
        
        with open(output_path, 'w') as f:
            for trace in traces:
                f.write(json.dumps(trace) + '\n')
        
        print(f"Exported {len(traces)} traces to {output_path}")


def export_training_data(output_path: str,
                        format: str = "jsonl",
                        limit: Optional[int] = None,
                        since_timestamp: Optional[int] = None,
                        quality_filter: Optional[DataQualityFilter] = None):
    """
    Convenience function to export training data
    
    Args:
        output_path: Path to output file
        format: Output format ("jsonl" or "parquet")
        limit: Maximum number of traces
        since_timestamp: Only export since this timestamp
        quality_filter: Optional quality filter to apply
    """
    exporter = TrainingDataExporter()
    
    if format == "parquet":
        exporter.export_to_parquet(output_path, limit=limit, since_timestamp=since_timestamp, quality_filter=quality_filter)
    else:
        exporter.export_to_jsonl(output_path, limit=limit, since_timestamp=since_timestamp, quality_filter=quality_filter)


if __name__ == "__main__":
    # CLI for exporting data
    import argparse
    
    parser = argparse.ArgumentParser(description="Export RA9 training data for Smart NN")
    parser.add_argument("--output", required=True, help="Output file path")
    parser.add_argument("--format", choices=["jsonl", "parquet"], default="jsonl")
    parser.add_argument("--limit", type=int, help="Maximum number of traces")
    parser.add_argument("--since", type=int, help="Only export since timestamp")
    
    args = parser.parse_args()
    export_training_data(
        output_path=args.output,
        format=args.format,
        limit=args.limit,
        since_timestamp=args.since
    )

