"""
Example: Using fake quantization for LLM MLP weights

This example demonstrates how to enable fake quantization when loading a Pi0 model.
Fake quantization simulates the effects of weight-only quantization (int8/int4) 
without using actual quantized kernels.
"""

from pathlib import Path
import jax
from openpi.models.pi0_config import Pi0Config, FakeQuantConfig
from openpi.models import model as _model
import jax.numpy as jnp


# Example 1: Enable 8-bit fake quantization
def example_8bit_fake_quant():
    """Load a model with 8-bit fake quantization applied to LLM MLP weights."""
    
    # Create config with fake quantization enabled
    config = Pi0Config(
        action_dim=7,
        action_horizon=10,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        fake_quant_config=FakeQuantConfig(
            enable=True,
            num_bits=8,
            quant_type="symmetric",
            per_channel=True,
        )
    )
    
    # Load checkpoint (fake quantization will be applied automatically)
    checkpoint_dir = Path("path/to/checkpoint")
    params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    
    # The load() method will apply fake quantization to LLM MLP weights
    model = config.load(params)
    
    return model


# Example 2: Enable 4-bit fake quantization
def example_4bit_fake_quant():
    """Load a model with 4-bit fake quantization applied to LLM MLP weights."""
    
    config = Pi0Config(
        action_dim=7,
        action_horizon=10,
        fake_quant_config=FakeQuantConfig(
            enable=True,
            num_bits=4,  # 4-bit quantization (more aggressive)
            quant_type="symmetric",
            per_channel=True,
        )
    )
    
    checkpoint_dir = Path("path/to/checkpoint")
    params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    model = config.load(params)
    
    return model


# Example 3: Disable fake quantization (default behavior)
def example_no_quant():
    """Load a model without fake quantization (normal float weights)."""
    
    config = Pi0Config(
        action_dim=7,
        action_horizon=10,
        # fake_quant_config is None by default, so no quantization
    )
    
    checkpoint_dir = Path("path/to/checkpoint")
    params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    model = config.load(params)
    
    return model


# Example 4: Using with policy loading
def example_policy_with_fake_quant():
    """
    To use fake quantization with a policy, modify the train_config before loading.
    
    This would typically be done by editing your config file or passing arguments.
    """
    from openpi.training.config import TrainConfig
    from openpi.policies.policy_config import create_trained_policy
    
    # Load your training config
    train_config = TrainConfig.from_name("pi05_libero")
    
    # Enable fake quantization
    train_config.model.fake_quant_config = FakeQuantConfig(
        enable=True,
        num_bits=8,
        quant_type="symmetric",
        per_channel=True,
    )
    
    # Load policy (fake quantization will be applied during model loading)
    policy = create_trained_policy(
        train_config=train_config,
        checkpoint_dir="path/to/checkpoint",
    )
    
    return policy


# Example 5: Direct parameter manipulation (advanced)
def example_direct_param_quant():
    """
    Advanced: Apply fake quantization directly to parameter dictionary.
    
    This is useful if you want to apply quantization without going through
    the config system.
    """
    from openpi.models import fake_quant
    
    # Load parameters
    checkpoint_dir = Path("path/to/checkpoint")
    params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
    
    # Apply fake quantization directly
    num_quantized = fake_quant.fake_quant_paligemma_llm_mlp_params_inplace(
        params,
        num_bits=8,
        quant_type="symmetric",
        per_channel=True,
    )
    print(f"Quantized {num_quantized} MLP weight tensors")
    
    # Now load model with quantized params
    config = Pi0Config(action_dim=7, action_horizon=10)
    model = config.load(params)
    
    return model


if __name__ == "__main__":
    print(__doc__)
    print("\nNote: These examples show the API usage.")
    print("Replace 'path/to/checkpoint' with actual checkpoint paths to run.")
