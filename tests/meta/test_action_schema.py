"""
Unit tests for Action schema and encoder/decoder
"""

import pytest
import numpy as np

from ra9.meta.smartnn.action_schema import Action, ActionEncoder, ActionDecoder


def test_action_creation():
    """Test Action creation"""
    action = Action(
        agent_list=["logic_v1", "creative_v1"],
        depth_budget=2,
        time_budgets={"logic_v1": 5000, "creative_v1": 3000},
        early_exit_threshold_bias=-0.05,
        do_memory_fetch=True,
        require_council=True,
        exploration_noise=0.02
    )
    
    assert len(action.agent_list) == 2
    assert action.depth_budget == 2
    assert action.do_memory_fetch is True


def test_action_dict_conversion():
    """Test Action to_dict and from_dict"""
    action = Action(
        agent_list=["logic_v1"],
        depth_budget=1,
        time_budgets={"logic_v1": 5000}
    )
    
    action_dict = action.to_dict()
    assert isinstance(action_dict, dict)
    assert "agent_list" in action_dict
    
    action_restored = Action.from_dict(action_dict)
    assert action_restored.agent_list == action.agent_list
    assert action_restored.depth_budget == action.depth_budget


def test_action_encoder_decoder_roundtrip():
    """Test that encoding and decoding produces similar action"""
    agent_vocab = ["logic_v1", "creative_v1", "emotion_v1"]
    
    encoder = ActionEncoder(
        agent_vocab=agent_vocab,
        max_depth=5,
        max_time_budget=10000
    )
    
    decoder = ActionDecoder(
        agent_vocab=agent_vocab,
        max_depth=5,
        max_time_budget=10000,
        agent_selection_threshold=0.5
    )
    
    original_action = Action(
        agent_list=["logic_v1", "creative_v1"],
        depth_budget=2,
        time_budgets={"logic_v1": 5000, "creative_v1": 3000},
        early_exit_threshold_bias=-0.05,
        do_memory_fetch=True,
        require_council=False,
        exploration_noise=0.1
    )
    
    # Encode
    encoded = encoder.encode(original_action)
    
    # Decode
    decoded_action = decoder.decode(encoded)
    
    # Check that decoded action is reasonable
    assert isinstance(decoded_action, Action)
    assert len(decoded_action.agent_list) > 0
    assert 1 <= decoded_action.depth_budget <= 5


def test_action_decoder_outputs():
    """Test that decoder produces valid actions"""
    agent_vocab = ["logic_v1", "creative_v1"]
    decoder = ActionDecoder(
        agent_vocab=agent_vocab,
        max_depth=5,
        max_time_budget=10000
    )
    
    # Create random output vector
    # Format: [agent_logits (vocab_size), depth_logit (1), time_budgets (vocab_size), 
    #          early_exit (1), memory_fetch (1), require_council (1), exploration (1)]
    encoder = ActionEncoder(agent_vocab=agent_vocab, max_depth=5, max_time_budget=10000)
    output_dim = encoder.get_action_dim()
    random_output = np.random.randn(output_dim)
    
    action = decoder.decode(random_output)
    
    assert isinstance(action, Action)
    assert isinstance(action.agent_list, list)
    assert 1 <= action.depth_budget <= 5
    assert isinstance(action.time_budgets, dict)
    assert isinstance(action.do_memory_fetch, bool)
    assert isinstance(action.require_council, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

