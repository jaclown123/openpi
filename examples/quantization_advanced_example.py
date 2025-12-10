"""Advanced quantization examples showing fine-grained control.

This script demonstrates:
1. Layer-level filtering with patterns
2. Different quantization bit widths (int4, int8, int16)
3. Selective quantization of specific modules (e.g., only GemmaMLP)
"""

import jax
import jax.numpy as jnp

from openpi.models import pi0_config, model
from openpi.models.quantization import QuantConfig


def example_quantize_only_mlp_layers():
    """Example 1: Quantize only MLP layers using layer name patterns."""
    print("=" * 60)
    print("Example 1: Quantize Only MLP Layers")
    print("=" * 60)
    
    # This will only quantize layers with "mlp" in their name
    config = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            dtype="int8",
            layer_name_patterns=["*mlp*"],  # Only MLP layers
        )
    )
    
    rng = jax.random.key(0)
    model = config.create(rng)
    
    print("✓ Created model with only MLP layers quantized")
    print("  Quantized layers: *mlp* (action_time_mlp_in, action_time_mlp_out, etc.)")
    print("  Non-quantized: action_in_proj, action_out_proj, state_proj")
    print()


def example_int4_quantization():
    """Example 2: Use int4 quantization for maximum compression."""
    print("=" * 60)
    print("Example 2: INT4 Quantization (4-bit)")
    print("=" * 60)
    
    # INT4 provides ~4x compression but with more accuracy loss
    config = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            dtype="int4",  # 4-bit quantization
            layer_name_patterns=["*action*"],  # Only action-related layers
        )
    )
    
    rng = jax.random.key(0)
    model = config.create(rng)
    
    print("✓ Created model with INT4 quantization")
    print("  Memory per weight: ~0.5 bytes (vs 4 bytes for float32)")
    print("  Compression ratio: ~8x")
    print("  Quantized layers: *action* patterns")
    print()


def example_exclude_critical_layers():
    """Example 3: Quantize all except critical output layers."""
    print("=" * 60)
    print("Example 3: Exclude Critical Output Layers")
    print("=" * 60)
    
    # Quantize all layers except the final output projection
    config = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            dtype="int8",
            exclude_layer_patterns=["*out_proj*"],  # Keep output layers in float
        )
    )
    
    rng = jax.random.key(0)
    model = config.create(rng)
    
    print("✓ Created model with selective quantization")
    print("  Quantized: All layers except *out_proj*")
    print("  Non-quantized: action_out_proj (critical for accuracy)")
    print()


def example_mixed_precision():
    """Example 4: Use different bit widths for different layers (requires multiple configs)."""
    print("=" * 60)
    print("Example 4: Mixed Precision Strategy")
    print("=" * 60)
    
    # Strategy: INT4 for internal MLP, INT8 for input/output
    # Note: This requires loading twice with different configs
    # Here we show the config setup
    
    config_int4_mlp = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            dtype="int4",
            layer_name_patterns=["*mlp*"],
        )
    )
    
    config_int8_io = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            dtype="int8",
            layer_name_patterns=["*proj*"],
        )
    )
    
    print("✓ Mixed precision configuration:")
    print("  INT4 (4-bit): MLP layers (*mlp*)")
    print("  INT8 (8-bit): Input/output projections (*proj*)")
    print("  Note: Requires custom loading logic for true mixed precision")
    print()


def example_module_based_filtering():
    """Example 5: Quantize based on module class names."""
    print("=" * 60)
    print("Example 5: Module-Based Filtering")
    print("=" * 60)
    
    # Only quantize Linear layers within GemmaMLP modules
    config = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            dtype="int8",
            module_name_patterns=["GemmaMLP"],  # Only in GemmaMLP modules
        )
    )
    
    print("✓ Configuration for module-based filtering:")
    print("  Target modules: GemmaMLP")
    print("  All Linear layers in GemmaMLP will be quantized")
    print("  Other Linear layers remain in float")
    print("  Note: Requires module name tracking in model creation")
    print()


def example_compare_dtypes():
    """Example 6: Compare different quantization types."""
    print("=" * 60)
    print("Example 6: Compare Quantization Types")
    print("=" * 60)
    
    from flax import nnx
    
    configs = {
        "float32": pi0_config.Pi0Config(action_dim=32, action_horizon=50, quant_config=None),
        "int16": pi0_config.Pi0Config(
            action_dim=32, action_horizon=50,
            quant_config=QuantConfig(enable=True, dtype="int16")
        ),
        "int8": pi0_config.Pi0Config(
            action_dim=32, action_horizon=50,
            quant_config=QuantConfig(enable=True, dtype="int8")
        ),
        "int4": pi0_config.Pi0Config(
            action_dim=32, action_horizon=50,
            quant_config=QuantConfig(enable=True, dtype="int4")
        ),
    }
    
    rng = jax.random.key(42)
    
    print(f"{'Type':<10} {'Bits':<8} {'Compression':<15} {'Accuracy':<15}")
    print("-" * 60)
    
    for name, config in configs.items():
        bits_per_weight = {
            "float32": 32,
            "int16": 16 + 32/16,  # int16 + scale overhead
            "int8": 8 + 32/8,      # int8 + scale overhead
            "int4": 4 + 32/4,      # int4 + scale overhead
        }
        
        compression = 32 / bits_per_weight[name]
        accuracy = {
            "float32": "Baseline",
            "int16": "~99%",
            "int8": "~95-98%",
            "int4": "~85-95%",
        }
        
        print(f"{name:<10} {bits_per_weight[name]:<8.1f} {compression:<15.2f}x {accuracy[name]:<15}")
    
    print()


def example_practical_gemma_mlp():
    """Example 7: Practical config for quantizing only Gemma MLP layers."""
    print("=" * 60)
    print("Example 7: Practical - Quantize Only Gemma MLP")
    print("=" * 60)
    
    # This is the most common use case: quantize the large MLP layers
    # in the transformer blocks while keeping embeddings/attention in float
    config = pi0_config.Pi0Config(
        action_dim=32,
        action_horizon=50,
        quant_config=QuantConfig(
            enable=True,
            dtype="int8",
            # Target patterns for Gemma MLP layers
            layer_name_patterns=[
                "*.mlp.gate_proj",
                "*.mlp.up_proj", 
                "*.mlp.down_proj",
            ],
            # Exclude embeddings and final layers
            exclude_layer_patterns=[
                "*.embed*",
                "*.lm_head*",
            ],
        )
    )
    
    print("✓ Practical configuration for Gemma MLP quantization:")
    print("  Quantized: gate_proj, up_proj, down_proj in MLP blocks")
    print("  Excluded: embeddings, language model head")
    print("  Expected memory savings: 30-40% of total model size")
    print("  Expected accuracy impact: < 2%")
    print()


def main():
    """Run all advanced examples."""
    print("\n" + "=" * 60)
    print("OpenPI Advanced Quantization Examples")
    print("=" * 60 + "\n")
    
    try:
        example_quantize_only_mlp_layers()
        example_int4_quantization()
        example_exclude_critical_layers()
        example_mixed_precision()
        example_module_based_filtering()
        example_compare_dtypes()
        example_practical_gemma_mlp()
        
        print("=" * 60)
        print("✓ All advanced examples completed successfully!")
        print("=" * 60 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
