"""Example script demonstrating weight-only quantization in OpenPI.

This script shows how to:
1. Load a pre-trained Pi0 model
2. Enable weight-only int8 quantization
3. Compare outputs between quantized and non-quantized models
"""

import jax
import jax.numpy as jnp

from openpi.models import pi0_config, model
from openpi.models.quantization import QuantConfig


def example_basic_quantization():
    """Basic example: create a quantized model from scratch."""
    print("=" * 60)
    print("Example 1: Basic Quantization")
    print("=" * 60)
    
    # Create config with quantization enabled
    config = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            num_bits=8,
            per_channel_axis=0,
        )
    )
    
    # Create model
    rng = jax.random.key(0)
    quantized_model = config.create(rng)
    
    print(f"✓ Created quantized model with int8 weights")
    print(f"  Action dim: {config.action_dim}")
    print(f"  Action horizon: {config.action_horizon}")
    print()


def example_load_and_quantize():
    """Load a float checkpoint and convert to quantized format."""
    print("=" * 60)
    print("Example 2: Load Float Checkpoint with Quantization")
    print("=" * 60)
    
    # Step 1: Create config with quantization
    config_quant = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            num_bits=8,
        )
    )
    
    # Step 2: Simulate loading parameters (in practice, load from checkpoint)
    # Create a dummy float model to get param structure
    config_float = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=None,  # No quantization
    )
    
    rng = jax.random.key(42)
    float_model = config_float.create(rng)
    
    # Get float parameters
    from flax import nnx
    _, state = nnx.split(float_model)
    float_params = state.to_pure_dict()
    
    print(f"✓ Loaded float checkpoint with {len(jax.tree_util.tree_leaves(float_params))} parameters")
    
    # Step 3: Load into quantized model (automatic conversion)
    quantized_model = config_quant.load(float_params)
    
    print(f"✓ Converted to quantized model")
    print(f"  Original params are automatically quantized to int8")
    print()
    
    return float_model, quantized_model


def example_compare_outputs():
    """Compare outputs between float and quantized models."""
    print("=" * 60)
    print("Example 3: Compare Float vs Quantized Outputs")
    print("=" * 60)
    
    float_model, quantized_model = example_load_and_quantize()
    
    # Create fake observation
    config = pi0_config.Pi0Config(action_dim=32, action_horizon=50)
    fake_obs = config.fake_obs(batch_size=2)
    
    # Run inference on both models
    rng = jax.random.key(0)
    
    print("Running inference on float model...")
    float_output = float_model(rng, fake_obs, train=False)
    
    print("Running inference on quantized model...")
    quant_output = quantized_model(rng, fake_obs, train=False)
    
    # Compare outputs
    diff = jnp.abs(float_output - quant_output)
    mean_diff = jnp.mean(diff)
    max_diff = jnp.max(diff)
    
    print(f"\n✓ Output comparison:")
    print(f"  Mean absolute difference: {mean_diff:.6f}")
    print(f"  Max absolute difference:  {max_diff:.6f}")
    print(f"  Float output range: [{jnp.min(float_output):.4f}, {jnp.max(float_output):.4f}]")
    print(f"  Quant output range: [{jnp.min(quant_output):.4f}, {jnp.max(quant_output):.4f}]")
    print()


def example_memory_savings():
    """Demonstrate memory savings from quantization."""
    print("=" * 60)
    print("Example 4: Memory Savings")
    print("=" * 60)
    
    from flax import nnx
    
    # Create both models
    config_float = pi0_config.Pi0Config(action_dim=32, action_horizon=50, quant_config=None)
    config_quant = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(enable=True, num_bits=8),
    )
    
    rng = jax.random.key(0)
    float_model = config_float.create(rng)
    quantized_model = config_quant.create(rng)
    
    # Calculate sizes
    _, float_state = nnx.split(float_model)
    _, quant_state = nnx.split(quantized_model)
    
    float_params = float_state.to_pure_dict()
    quant_params = quant_state.to_pure_dict()
    
    def calculate_size(params):
        """Calculate total size in MB."""
        total_bytes = 0
        for leaf in jax.tree_util.tree_leaves(params):
            if isinstance(leaf, jnp.ndarray):
                total_bytes += leaf.nbytes
        return total_bytes / (1024 ** 2)
    
    float_size_mb = calculate_size(float_params)
    quant_size_mb = calculate_size(quant_params)
    savings_pct = (1 - quant_size_mb / float_size_mb) * 100
    
    print(f"✓ Memory usage:")
    print(f"  Float model:     {float_size_mb:.2f} MB")
    print(f"  Quantized model: {quant_size_mb:.2f} MB")
    print(f"  Savings:         {float_size_mb - quant_size_mb:.2f} MB ({savings_pct:.1f}%)")
    print()


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("OpenPI Weight-Only Quantization Examples")
    print("=" * 60 + "\n")
    
    try:
        example_basic_quantization()
        example_load_and_quantize()
        example_compare_outputs()
        example_memory_savings()
        
        print("=" * 60)
        print("✓ All examples completed successfully!")
        print("=" * 60 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
