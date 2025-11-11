"""
Supervised Imitation Learning for Smart NN

Trains Smart NN to mimic historical routing and decision patterns from RA9 logs.
"""

import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import argparse
from tqdm import tqdm

from .model import SmartNNModel, SmartNNLoss, save_model, load_model
from .state_encoder import StateEncoder
from .action_schema import ActionEncoder, ActionDecoder
from .data_export import TrainingDataExporter


class SmartNNDataset(Dataset):
    """Dataset for Smart NN training"""
    
    def __init__(self, examples: List[Dict[str, Any]]):
        """
        Args:
            examples: List of training examples with 'state' and 'action' keys
        """
        self.examples = [ex for ex in examples if ex.get("action") is not None]
        
        if not self.examples:
            raise ValueError("No valid examples with actions found")
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        state = torch.FloatTensor(example["state"])
        action = torch.FloatTensor(example["action"])
        return {"state": state, "action": action}


def train_imitation(
    training_data_path: str,
    output_model_path: str,
    agent_vocab: List[str],
    state_dim: int,
    batch_size: int = 64,
    num_epochs: int = 50,
    learning_rate: float = 1e-4,
    validation_split: float = 0.2,
    hidden_dim: int = 256,
    output_dim: int = 128,
    device: Optional[str] = None,
    resume_from: Optional[str] = None,
    weight_decay: float = 0.0,
    early_stop_patience: int = 0,
    reduce_lr_on_plateau: bool = False,
    stratify_by: Optional[str] = None,
    seed: Optional[int] = None
):
    """
    Train Smart NN model using supervised imitation learning
    
    Args:
        training_data_path: Path to training data (JSONL or Parquet)
        output_model_path: Path to save trained model
        agent_vocab: List of agent IDs
        state_dim: Dimension of state vector
        batch_size: Training batch size
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        validation_split: Fraction of data for validation
        hidden_dim: Hidden layer dimension
        output_dim: Intermediate output dimension
        device: Device to use ('cpu' or 'cuda')
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Using device: {device}")
    
    # Seed
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    # Load training data
    print("Loading training data...")
    examples = load_training_data(training_data_path)
    print(f"Loaded {len(examples)} examples")
    
    # Filter examples with actions
    valid_examples = [ex for ex in examples if ex.get("action") is not None]
    print(f"Valid examples with actions: {len(valid_examples)}")
    
    if len(valid_examples) == 0:
        raise ValueError("No valid training examples found")
    
    # Auto-detect dimensions from data if not provided
    if state_dim is None or state_dim <= 0:
        actual_state_dim = len(valid_examples[0]["state"])
        print(f"Auto-detected state_dim from data: {actual_state_dim}")
        state_dim = actual_state_dim
    else:
        # Verify dimension matches
        actual_state_dim = len(valid_examples[0]["state"])
        if actual_state_dim != state_dim:
            print(f"Warning: Specified state_dim ({state_dim}) doesn't match data ({actual_state_dim}). Using data dimension.")
            state_dim = actual_state_dim
    
    # Verify action dimension matches agent vocab
    actual_action_dim = len(valid_examples[0]["action"])
    expected_action_dim = len(agent_vocab) * 2 + 1 + 1 + 2 + 1
    if actual_action_dim != expected_action_dim:
        print(f"Warning: Action dimension mismatch. Data: {actual_action_dim}, Expected: {expected_action_dim}")
    
    # Shuffle before splitting
    random.shuffle(valid_examples)

    # Split train/val with optional stratification
    if stratify_by:
        buckets = {}
        for ex in valid_examples:
            key = None
            if stratify_by == "complexity":
                key = ex.get("metadata", {}).get("complexity", "unknown")
            else:
                key = ex.get("metadata", {}).get(stratify_by, "unknown")
            buckets.setdefault(key, []).append(ex)
        train_examples = []
        val_examples = []
        for key, items in buckets.items():
            n = len(items)
            split_idx = int(n * (1 - validation_split))
            train_examples.extend(items[:split_idx])
            val_examples.extend(items[split_idx:])
    else:
    split_idx = int(len(valid_examples) * (1 - validation_split))
    train_examples = valid_examples[:split_idx]
    val_examples = valid_examples[split_idx:]
    
    print(f"Train examples: {len(train_examples)}, Val examples: {len(val_examples)}")
    
    # Create datasets
    train_dataset = SmartNNDataset(train_examples)
    val_dataset = SmartNNDataset(val_examples)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create or resume model
    agent_vocab_size = len(agent_vocab)
    if resume_from:
        try:
            model_loaded, loaded_vocab, loaded_state_dim = load_model(resume_from, device=device)
            # If loaded vocab/state dim differ, warn but proceed using loaded config
            if loaded_vocab != agent_vocab:
                print("Warning: Loaded agent_vocab differs from provided agent_vocab. Using loaded vocab.")
                agent_vocab = loaded_vocab
                agent_vocab_size = len(agent_vocab)
            if loaded_state_dim != state_dim:
                print(f"Warning: Loaded state_dim ({loaded_state_dim}) differs from provided ({state_dim}). Using loaded state_dim.")
                state_dim = loaded_state_dim
            model = model_loaded.to(device)
            print(f"Resumed model from {resume_from}")
        except Exception as e:
            print(f"Failed to resume from {resume_from}: {e}. Starting fresh model.")
            model = SmartNNModel(
                state_dim=state_dim,
                agent_vocab_size=agent_vocab_size,
                hidden_dim=hidden_dim,
                output_dim=output_dim
            ).to(device)
    else:
        model = SmartNNModel(
            state_dim=state_dim,
            agent_vocab_size=agent_vocab_size,
            hidden_dim=hidden_dim,
            output_dim=output_dim
        ).to(device)
    
    # Create loss function (emphasize agent selection accuracy)
    criterion = SmartNNLoss(
        agent_loss_weight=2.0,  # Double weight for agent selection
        depth_loss_weight=0.5,
        time_budget_loss_weight=0.3,
        early_exit_loss_weight=0.2,
        flag_loss_weight=0.3,
        exploration_loss_weight=0.1
    )
    
    # Create optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = None
    if reduce_lr_on_plateau:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-6)
    
    # Training loop
    best_val_loss = float('inf')
    # Early stopping patience (0 disables early stopping beyond best checkpointing)
    patience = early_stop_patience if early_stop_patience and early_stop_patience > 0 else 10
    patience_counter = 0
    
    print("\nStarting training...")
    for epoch in range(num_epochs):
        # Train
        model.train()
        train_losses = []
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            states = batch["state"].to(device)
            actions = batch["action"].to(device)
            
            optimizer.zero_grad()
            outputs = model(states)
            loss, loss_dict = criterion(outputs, actions)
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss_dict)
        
        # Validation
        model.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                states = batch["state"].to(device)
                actions = batch["action"].to(device)
                
                outputs = model(states)
                loss, loss_dict = criterion(outputs, actions)
                val_losses.append(loss_dict)
        
        # Aggregate losses
        avg_train_loss = np.mean([l["total"] for l in train_losses])
        avg_val_loss = np.mean([l["total"] for l in val_losses])
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        # Step LR scheduler on val loss
        if scheduler is not None:
            scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, LR: {current_lr:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            # Save model
            save_model(model, agent_vocab, state_dim, output_model_path)
            print(f"Saved best model to {output_model_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping after {epoch+1} epochs")
                break
    
    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f}")


def load_training_data(data_path: str) -> List[Dict[str, Any]]:
    """Load training data from JSONL or Parquet file"""
    path = Path(data_path)
    
    if path.suffix == ".jsonl":
        examples = []
        with open(path, 'r') as f:
            for line in f:
                examples.append(json.loads(line))
        return examples
    elif path.suffix == ".parquet":
        import pandas as pd
        df = pd.read_parquet(path)
        examples = []
        for _, row in df.iterrows():
            example = {
                "state": json.loads(row["state"]),
                "action": json.loads(row["action"]) if pd.notna(row["action"]) else None,
                "reward": {
                    "total_reward": row["reward_total"],
                    "correctness_score": row["reward_correctness"],
                    "latency_penalty": row["reward_latency"],
                    "token_cost_penalty": row["reward_cost"],
                    "safety_penalty": row["reward_safety"],
                    "privacy_penalty": row["reward_privacy"]
                },
                "metadata": {
                    "event_id": row["event_id"],
                    "job_id": row["job_id"],
                    "timestamp": row["timestamp"],
                    "query": row["query"]
                }
            }
            examples.append(example)
        return examples
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Smart NN using imitation learning")
    parser.add_argument("--data", required=True, help="Path to training data (JSONL/Parquet)")
    parser.add_argument("--output", required=True, help="Path to save trained model")
    parser.add_argument("--agent-vocab", nargs="+", default=["logic_v1", "creative_v1", "emotion_v1", "strategy_v1"],
                        help="List of agent IDs")
    parser.add_argument("--state-dim", type=int, help="State dimension (auto-detected if not provided)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--resume-from", type=str, default=None, help="Path to an existing model checkpoint to resume training from")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="L2 weight decay for AdamW")
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Early stopping patience (0 disables custom; defaults to 10)")
    parser.add_argument("--reduce-lr-on-plateau", action="store_true", help="Enable ReduceLROnPlateau scheduler on validation loss")
    parser.add_argument("--stratify-by", type=str, default=None, help="Stratify train/val split by metadata field (e.g., 'complexity')")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling and reproducibility")
    
    args = parser.parse_args()
    
    # Auto-detect state_dim if not provided
    state_dim = args.state_dim
    if state_dim is None:
        encoder = StateEncoder()
        state_dim = encoder.get_feature_dim()
    
    train_imitation(
        training_data_path=args.data,
        output_model_path=args.output,
        agent_vocab=args.agent_vocab,
        state_dim=state_dim,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        validation_split=args.val_split,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        device=None,
        resume_from=args.resume_from,
        weight_decay=args.weight_decay,
        early_stop_patience=args.early_stop_patience,
        reduce_lr_on_plateau=args.reduce_lr_on_plateau,
        stratify_by=args.stratify_by,
        seed=args.seed
    )

