"""
Data Quality Filters for Smart NN Training

Filters and validates training data to ensure we only train on high-quality examples.
Addresses concerns about:
- System evolution (outdated patterns)
- Errors and failures in logs
- Low-quality outcomes
"""

from typing import List, Dict, Any, Optional, Callable
from datetime import datetime, timedelta
import json


class DataQualityFilter:
    """Filters training data based on quality criteria"""
    
    def __init__(self,
                 min_correctness_score: float = 0.5,
                 exclude_failed: bool = True,
                 exclude_speculative: bool = False,
                 max_age_days: Optional[int] = None,
                 require_approved: bool = False,
                 min_final_score: Optional[float] = None,
                 exclude_quick_eval: bool = False):
        """
        Args:
            min_correctness_score: Minimum correctness score (0.0-1.0)
            exclude_failed: Exclude failed outcomes (correctness_score == 0.0)
            exclude_speculative: Exclude speculative outcomes (correctness_score == 0.5)
            max_age_days: Exclude data older than N days (None = no age limit)
            require_approved: Only include approved outcomes (correctness_score == 1.0)
            min_final_score: Minimum final_score from council evaluation
            exclude_quick_eval: Exclude quick evaluation paths (may be shortcuts)
        """
        self.min_correctness_score = min_correctness_score
        self.exclude_failed = exclude_failed
        self.exclude_speculative = exclude_speculative
        self.max_age_days = max_age_days
        self.require_approved = require_approved
        self.min_final_score = min_final_score
        self.exclude_quick_eval = exclude_quick_eval
    
    def filter_examples(self, examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filter training examples based on quality criteria
        
        Returns:
            Filtered list of examples
        """
        filtered = []
        
        for example in examples:
            if self._should_include(example):
                filtered.append(example)
        
        return filtered
    
    def _should_include(self, example: Dict[str, Any]) -> bool:
        """Check if example should be included"""
        reward = example.get("reward", {})
        metadata = example.get("metadata", {})
        
        # Check correctness score (use raw_correctness if available, otherwise correctness_score)
        # Handle both old format (just correctness_score) and new format (has raw_correctness)
        raw_correctness = reward.get("raw_correctness")
        correctness_score = reward.get("correctness_score", 0.0)
        
        # For old format: if raw_correctness not present, use correctness_score
        # For new format: prefer raw_correctness as it's the unadjusted score
        correctness = raw_correctness if raw_correctness is not None else correctness_score
        
        if correctness < self.min_correctness_score:
            return False
        
        # Exclude failed outcomes (check approved flag for reliability)
        if self.exclude_failed:
            is_approved = reward.get("approved", False)
            is_speculative = reward.get("speculative", False)
            if not is_approved and not is_speculative:
                return False  # Failed
            if correctness == 0.0:
                return False
        
        # Exclude speculative outcomes
        if self.exclude_speculative:
            is_speculative = reward.get("speculative", False)
            if is_speculative:
                return False
        
        # Require approved outcomes
        if self.require_approved:
            is_approved = reward.get("approved", False)
            if not is_approved:
                return False
        
        # Check age (if timestamp available)
        if self.max_age_days and "timestamp" in metadata:
            timestamp = metadata["timestamp"]
            if isinstance(timestamp, int):
                age_days = (datetime.now().timestamp() - timestamp) / (24 * 3600)
                if age_days > self.max_age_days:
                    return False
        
        # Check final score (if available in metadata/raw data)
        # This would need to be extracted from original log entry
        # For now, use reward components as proxy
        
        return True
    
    def get_quality_stats(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get quality statistics for a dataset"""
        if not examples:
            return {"total": 0}
        
        stats = {
            "total": len(examples),
            "approved": 0,
            "speculative": 0,
            "failed": 0,
            "has_actions": 0,
            "avg_correctness": 0.0,
            "avg_reward": 0.0
        }
        
        total_correctness = 0.0
        total_reward = 0.0
        
        for example in examples:
            reward = example.get("reward", {})
            correctness = reward.get("correctness_score", 0.0)
            total_reward += reward.get("total_reward", 0.0)
            total_correctness += correctness
            
            # Use approved/speculative flags for more reliable classification
            is_approved = reward.get("approved", False)
            is_speculative = reward.get("speculative", False)
            
            if is_approved:
                stats["approved"] += 1
            elif is_speculative:
                stats["speculative"] += 1
            elif correctness == 0.0:
                stats["failed"] += 1
            
            if example.get("action"):
                stats["has_actions"] += 1
        
        stats["avg_correctness"] = total_correctness / len(examples)
        stats["avg_reward"] = total_reward / len(examples)
        stats["approval_rate"] = stats["approved"] / stats["total"]
        
        return stats


class DataCleaner:
    """Cleans and validates training data"""
    
    @staticmethod
    def validate_example(example: Dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        Validate a training example
        
        Returns:
            (is_valid, error_message)
        """
        # Check required fields
        if "state" not in example:
            return False, "Missing 'state' field"
        
        if "action" not in example:
            return False, "Missing 'action' field"
        
        if "reward" not in example:
            return False, "Missing 'reward' field"
        
        # Check state is list/array
        state = example["state"]
        if not isinstance(state, list):
            return False, f"State must be list, got {type(state)}"
        
        if len(state) == 0:
            return False, "State is empty"
        
        # Check action is list/array
        action = example["action"]
        if action is not None:
            if not isinstance(action, list):
                return False, f"Action must be list, got {type(action)}"
            
            if len(action) == 0:
                return False, "Action is empty"
        
        # Check reward structure
        reward = example["reward"]
        if not isinstance(reward, dict):
            return False, "Reward must be dict"
        
        required_reward_fields = ["correctness_score", "total_reward"]
        for field in required_reward_fields:
            if field not in reward:
                return False, f"Missing reward field: {field}"
        
        return True, None
    
    @staticmethod
    def clean_examples(examples: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[str]]:
        """
        Clean and validate examples
        
        Returns:
            (cleaned_examples, error_messages)
        """
        cleaned = []
        errors = []
        
        for i, example in enumerate(examples):
            is_valid, error = DataCleaner.validate_example(example)
            
            if is_valid:
                cleaned.append(example)
            else:
                event_id = example.get("metadata", {}).get("event_id", f"example_{i}")
                errors.append(f"{event_id}: {error}")
        
        return cleaned, errors


def filter_training_data(input_file: str,
                        output_file: str,
                        quality_filter: Optional[DataQualityFilter] = None,
                        min_examples: int = 10) -> Dict[str, Any]:
    """
    Filter and clean training data from file
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        quality_filter: Optional quality filter
        min_examples: Minimum examples required after filtering
        
    Returns:
        Statistics dictionary
    """
    # Load examples
    examples = []
    with open(input_file, 'r') as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    
    print(f"Loaded {len(examples)} examples from {input_file}")
    
    # Clean examples
    cleaned, errors = DataCleaner.clean_examples(examples)
    if errors:
        print(f"⚠️  Removed {len(errors)} invalid examples:")
        for error in errors[:10]:  # Show first 10
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
    
    # Apply quality filter
    if quality_filter:
        # Get stats before filtering
        stats_before = quality_filter.get_quality_stats(cleaned)
        print(f"\n📊 Quality stats before filtering:")
        print(f"  Total: {stats_before['total']}")
        print(f"  Approved: {stats_before['approved']} ({stats_before['approval_rate']*100:.1f}%)")
        print(f"  Speculative: {stats_before['speculative']}")
        print(f"  Failed: {stats_before['failed']}")
        print(f"  Avg correctness: {stats_before['avg_correctness']:.2f}")
        
        filtered = quality_filter.filter_examples(cleaned)
        print(f"\n✅ Filtered to {len(filtered)} examples")
        
        if len(filtered) < min_examples:
            raise ValueError(
                f"After filtering, only {len(filtered)} examples remain "
                f"(minimum required: {min_examples}). Consider relaxing filters."
            )
        
        stats_after = quality_filter.get_quality_stats(filtered)
        print(f"\n📊 Quality stats after filtering:")
        print(f"  Total: {stats_after['total']}")
        print(f"  Approved: {stats_after['approved']} ({stats_after['approval_rate']*100:.1f}%)")
        print(f"  Avg correctness: {stats_after['avg_correctness']:.2f}")
    else:
        filtered = cleaned
    
    # Write filtered data
    with open(output_file, 'w') as f:
        for example in filtered:
            f.write(json.dumps(example) + '\n')
    
    print(f"\n💾 Saved {len(filtered)} examples to {output_file}")
    
    return {
        "input_count": len(examples),
        "cleaned_count": len(cleaned),
        "filtered_count": len(filtered),
        "removed_invalid": len(errors),
        "removed_by_filter": len(cleaned) - len(filtered) if quality_filter else 0
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Filter and clean training data")
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--min-correctness", type=float, default=0.5, help="Minimum correctness score")
    parser.add_argument("--exclude-failed", action="store_true", help="Exclude failed outcomes")
    parser.add_argument("--exclude-speculative", action="store_true", help="Exclude speculative outcomes")
    parser.add_argument("--only-approved", action="store_true", help="Only include approved outcomes")
    parser.add_argument("--max-age-days", type=int, help="Maximum age in days")
    parser.add_argument("--min-examples", type=int, default=10, help="Minimum examples required")
    
    args = parser.parse_args()
    
    quality_filter = DataQualityFilter(
        min_correctness_score=args.min_correctness,
        exclude_failed=args.exclude_failed,
        exclude_speculative=args.exclude_speculative,
        require_approved=args.only_approved,
        max_age_days=args.max_age_days
    )
    
    stats = filter_training_data(
        input_file=args.input,
        output_file=args.output,
        quality_filter=quality_filter,
        min_examples=args.min_examples
    )
    
    print(f"\n✅ Done! Statistics:")
    print(f"  Input: {stats['input_count']}")
    print(f"  Removed (invalid): {stats['removed_invalid']}")
    print(f"  Removed (filter): {stats['removed_by_filter']}")
    print(f"  Output: {stats['filtered_count']}")

