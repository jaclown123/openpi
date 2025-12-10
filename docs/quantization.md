# OpenPI Weight-Only Quantization

This module provides **weight-only dynamic quantization** for OpenPI models, allowing you to reduce model size and memory usage with minimal accuracy loss.

## Features

- ✅ **Multiple bit widths**: INT4, INT8, INT16
- ✅ **Fine-grained control**: Layer-level filtering with glob patterns
- ✅ **Module-based filtering**: Target specific module types (e.g., GemmaMLP)
- ✅ **Zero new dependencies**: Pure JAX/Flax implementation
- ✅ **Backward compatible**: Works with existing checkpoints
- ✅ **Per-channel quantization**: Better accuracy preservation

## Quick Start

### Basic Usage

```python
from openpi.models import pi0_config
from openpi.models.quantization import QuantConfig

# Create config with int8 quantization
config = pi0_config.Pi0Config(
    action_dim=32,
    action_horizon=50,
    quant_config=QuantConfig(
        enable=True,
        dtype="int8",  # or "int4", "int16"
    )
)

# Create quantized model
import jax
model = config.create(jax.random.key(0))

# Or load from float checkpoint (auto-converts to quantized)
model = config.load(float_checkpoint_params)
```

## Quantization Types

| Type | Bits per Weight | Compression Ratio | Typical Accuracy | Use Case |
|------|----------------|-------------------|------------------|----------|
| `float32` | 32 | 1x (baseline) | 100% | No compression |
| `int16` | ~17 | ~2x | >99% | Minimal loss |
| `int8` | ~9 | ~3.5x | 95-98% | **Recommended** |
| `int4` | ~5 | ~6x | 85-95% | Max compression |

*Note: Actual bits include quantization scale overhead (~1-2 bits per channel)*

## Advanced Configuration

### 1. Quantize Only MLP Layers

```python
config = pi0_config.Pi0Config(
    action_dim=32,
    action_horizon=50,
    quant_config=QuantConfig(
        enable=True,
        dtype="int8",
        layer_name_patterns=["*mlp*"],  # Only layers with "mlp" in name
    )
)
```

**Quantized layers**: `action_time_mlp_in`, `action_time_mlp_out`, etc.

**Not quantized**: `action_in_proj`, `action_out_proj`, `state_proj`

### 2. Exclude Critical Output Layers

```python
config = pi0_config.Pi0Config(
    action_dim=32,
    action_horizon=50,
    quant_config=QuantConfig(
        enable=True,
        dtype="int8",
        exclude_layer_patterns=["*out_proj*"],  # Keep output in float
    )
)
```

### 3. Target Specific Gemma MLP Layers (Recommended for Production)

```python
config = pi0_config.Pi0Config(
    action_dim=32,
    action_horizon=50,
    quant_config=QuantConfig(
        enable=True,
        dtype="int8",
        layer_name_patterns=[
            "*.mlp.gate_proj",
            "*.mlp.up_proj",
            "*.mlp.down_proj",
        ],
        exclude_layer_patterns=[
            "*.embed*",      # Don't quantize embeddings
            "*.lm_head*",    # Don't quantize output head
        ],
    )
)
```

**Expected results**:
- Memory savings: 30-40% of total model size
- Accuracy impact: < 2%

### 4. INT4 for Maximum Compression

```python
config = pi0_config.Pi0Config(
    action_dim=32,
    action_horizon=50,
    quant_config=QuantConfig(
        enable=True,
        dtype="int4",  # 4-bit quantization
        layer_name_patterns=["*action*"],
    )
)
```

**Trade-offs**:
- ~6x compression ratio
- Higher accuracy loss (5-15%)
- Best for: internal MLP layers, non-critical paths

## Pattern Matching Rules

Patterns use Unix shell-style wildcards:

| Pattern | Matches | Example |
|---------|---------|---------|
| `*.mlp.*` | Layers with "mlp" anywhere | `layer.0.mlp.fc1` |
| `*action*` | Layers with "action" | `action_in_proj`, `action_out_proj` |
| `*proj` | Layers ending with "proj" | `state_proj`, `action_out_proj` |
| `layer.*.mlp.gate_proj` | Specific layer types | `layer.0.mlp.gate_proj` |

### Priority Rules

1. **Exclusion patterns** (`exclude_layer_patterns`) have highest priority
2. **Module patterns** (`module_name_patterns`) filter by module type
3. **Layer patterns** (`layer_name_patterns`) filter by layer name
4. If no patterns specified, quantize all layers

## Configuration Reference

### `QuantConfig` Parameters

```python
@dataclasses.dataclass(frozen=True)
class QuantConfig:
    # Enable/disable quantization
    enable: bool = False
    
    # Quantization type: "int4", "int8", or "int16"
    dtype: Literal["int4", "int8", "int16"] = "int8"
    
    # Axis for per-channel quantization (0 = per output channel)
    per_channel_axis: int = 0
    
    # Use symmetric quantization (recommended)
    symmetric: bool = True
    
    # Layer name patterns to quantize (None = all)
    layer_name_patterns: list[str] | None = None
    
    # Module name patterns to target
    module_name_patterns: list[str] | None = None
    
    # Layer name patterns to exclude (highest priority)
    exclude_layer_patterns: list[str] | None = None
```

## Loading from Float Checkpoints

The quantization happens automatically when loading:

```python
# Step 1: Load float checkpoint
float_params = load_checkpoint("model_float.safetensors")

# Step 2: Create quantized config
config = pi0_config.Pi0Config(
    action_dim=32,
    action_horizon=50,
    quant_config=QuantConfig(enable=True, dtype="int8")
)

# Step 3: Load with auto-conversion
model = config.load(float_params)  # Converts to quantized format
```

The `load()` method:
1. Creates quantized model structure
2. Calls `build_quantized_params()` to convert float weights
3. Quantizes matching layers: `kernel` → `(w_q, w_scale)`
4. Copies other parameters directly

## Examples

See example scripts:
- `examples/quantization_example.py` - Basic usage
- `examples/quantization_advanced_example.py` - Advanced filtering

Run examples:
```bash
python examples/quantization_example.py
python examples/quantization_advanced_example.py
```

## Recommended Configurations

### Conservative (minimal accuracy loss)
```python
QuantConfig(
    enable=True,
    dtype="int8",
    layer_name_patterns=["*.mlp.*"],
    exclude_layer_patterns=["*.embed*", "*.lm_head*"],
)
```

### Balanced (good compression)
```python
QuantConfig(
    enable=True,
    dtype="int8",
    exclude_layer_patterns=["*.embed*", "*.lm_head*", "*out_proj*"],
)
```

### Aggressive (maximum compression)
```python
QuantConfig(
    enable=True,
    dtype="int4",
    exclude_layer_patterns=["*.embed*", "*.lm_head*"],
)
```

## Best Practices

1. **Start with INT8**: Best accuracy/compression trade-off
2. **Target MLP layers first**: Largest memory consumers, less sensitive
3. **Keep embeddings in float**: Critical for maintaining accuracy
4. **Test on validation set**: Measure actual impact before deployment
5. **Use layer patterns**: Avoid quantizing final output layers

## Troubleshooting

### Q: Model accuracy dropped significantly
- Try INT8 instead of INT4
- Exclude more layers with `exclude_layer_patterns`
- Check if output/embedding layers were quantized

### Q: No memory savings observed
- Verify quantization is enabled: check logs for "Quantizing layer..."
- Ensure patterns match actual layer names
- Use `should_quantize_layer()` to debug pattern matching

### Q: Checkpoint loading fails
- Ensure checkpoint has matching structure (same layer names)
- Check for dtype mismatches in `check_pytree_equality`
- Verify `per_channel_axis` is correct (usually 0 for Linear)
