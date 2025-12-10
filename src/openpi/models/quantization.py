"""Weight-only dynamic quantization utilities for OpenPI.

This module provides quantization configuration and utilities for performing
per-channel int8 weight quantization on JAX/Flax models without introducing
additional dependencies beyond the existing JAX/Flax stack.
"""

import dataclasses
import fnmatch
from typing import Literal

import jax.numpy as jnp

import openpi.shared.array_typing as at

# Supported quantization types
QuantType = Literal["int4", "int8", "int16"]

# Mapping from string type to number of bits
QUANT_TYPE_TO_BITS = {
    "int4": 4,
    "int8": 8,
    "int16": 16,
}


@dataclasses.dataclass(frozen=True)
class QuantConfig:
    """Configuration for weight-only quantization.
    
    Attributes:
        enable: Whether to enable quantization.
        
        dtype: Quantization data type. Supported values:
            - "int8" (default): 8-bit quantization, good balance of size and accuracy
            - "int4": 4-bit quantization, more aggressive compression
            - "int16": 16-bit quantization, minimal accuracy loss
        
        per_channel_axis: Axis along which to compute per-channel scales.
            For Linear layers with weight shape [out_features, in_features],
            use axis=0 for per-output-channel quantization.
        
        symmetric: Whether to use symmetric quantization (centered at 0).
        
        layer_name_patterns: List of glob patterns to match layer names for quantization.
            If None or empty, quantize all Linear layers.
            Examples:
            - ["*.mlp.*"]: Only quantize MLP layers
            - ["*action*"]: Only quantize layers with "action" in name
            - ["*.mlp.*", "*proj*"]: Quantize MLP layers and projection layers
            Patterns use Unix shell-style wildcards (*, ?, [seq], [!seq]).
        
        module_name_patterns: List of glob patterns to match module class names.
            If specified, only quantize Linear layers within matching module types.
            Examples:
            - ["GemmaMLP"]: Only quantize Linear layers in GemmaMLP modules
            - ["*MLP", "*Attention"]: Quantize Linear in MLP and Attention modules
        
        exclude_layer_patterns: List of glob patterns for layers to exclude.
            Takes precedence over layer_name_patterns.
            Example: ["*.embed*", "*.lm_head*"] to exclude embeddings and LM head.
    
    Example:
        >>> # Only quantize MLP layers with int8
        >>> config = QuantConfig(
        ...     enable=True,
        ...     dtype="int8",
        ...     layer_name_patterns=["*.mlp.*"],
        ... )
        >>> 
        >>> # Quantize all Linear in GemmaMLP with int4
        >>> config = QuantConfig(
        ...     enable=True,
        ...     dtype="int4",
        ...     module_name_patterns=["GemmaMLP"],
        ... )
    """
    enable: bool = False
    dtype: QuantType = "int8"
    per_channel_axis: int = 0
    symmetric: bool = True
    
    # Fine-grained control over which layers to quantize
    layer_name_patterns: list[str] | None = None
    module_name_patterns: list[str] | None = None
    exclude_layer_patterns: list[str] | None = None
    
    @property
    def num_bits(self) -> int:
        """Get number of bits from dtype."""
        return QUANT_TYPE_TO_BITS[self.dtype]
    
    def should_quantize_layer(self, layer_name: str, module_name: str | None = None) -> bool:
        """Check if a layer should be quantized based on configured patterns.
        
        Args:
            layer_name: Full path name of the layer (e.g., "model.layer.0.mlp.fc1").
            module_name: Class name of the parent module (e.g., "GemmaMLP").
        
        Returns:
            True if the layer should be quantized, False otherwise.
        """
        if not self.enable:
            return False
        
        # Check exclusion patterns first (highest priority)
        if self.exclude_layer_patterns:
            for pattern in self.exclude_layer_patterns:
                if fnmatch.fnmatch(layer_name, pattern):
                    return False
        
        # Check module name patterns
        if self.module_name_patterns and module_name:
            module_match = any(
                fnmatch.fnmatch(module_name, pattern)
                for pattern in self.module_name_patterns
            )
            if not module_match:
                return False
        
        # Check layer name patterns
        if self.layer_name_patterns:
            layer_match = any(
                fnmatch.fnmatch(layer_name, pattern)
                for pattern in self.layer_name_patterns
            )
            return layer_match
        
        # If no patterns specified, quantize all layers
        return True


def quantize_weight_per_channel(
    w: at.Float[at.Array, "..."],
    num_bits: int = 8,
    axis: int = 0,
) -> tuple[at.Array, at.Float[at.Array, "..."]]:
    """Quantize a weight tensor using per-channel symmetric quantization.
    
    This function performs symmetric quantization:
        w_quantized = round(w / scale)
        w_dequantized ≈ w_quantized * scale
    
    Args:
        w: Input weight tensor to quantize.
        num_bits: Number of bits for quantization (4, 8, or 16).
        axis: Axis along which to compute per-channel scales.
    
    Returns:
        A tuple of (quantized_weight, scale):
            - quantized_weight: Quantized tensor with appropriate dtype:
                * int8 for num_bits=8
                * int8 for num_bits=4 (packed, but stored as int8 for simplicity)
                * int16 for num_bits=16
            - scale: float32 tensor with shape matching w except axis dimension is 1
    
    Example:
        >>> w = jnp.array([[1.0, 2.0], [3.0, 4.0]])  # shape [2, 2]
        >>> w_q, scale = quantize_weight_per_channel(w, num_bits=8, axis=0)
        >>> w_q.shape, scale.shape
        ((2, 2), (2, 1))
    """
    # Calculate quantization range for symmetric quantization
    # For int8: [-127, 127], int4: [-7, 7], int16: [-32767, 32767]
    qmax = (1 << (num_bits - 1)) - 1
    qmin = -(1 << (num_bits - 1)) + 1  # +1 for symmetry (avoid -2^(n-1))

    # Compute per-channel maximum absolute value
    max_abs = jnp.max(jnp.abs(w), axis=axis, keepdims=True)
    
    # Compute scale: scale = max_abs / qmax
    # Handle zero max_abs to avoid division by zero
    scale = jnp.where(max_abs == 0, 1.0, max_abs / qmax)

    # Quantize: w_q = round(w / scale)
    w_q = jnp.round(w / scale)
    
    # Clip to quantization range
    w_q = jnp.clip(w_q, qmin, qmax)
    
    # Cast to appropriate dtype based on num_bits
    if num_bits <= 8:
        w_q = w_q.astype(jnp.int8)
    elif num_bits <= 16:
        w_q = w_q.astype(jnp.int16)
    else:
        raise ValueError(f"Unsupported num_bits: {num_bits}. Supported: 4, 8, 16")

    # Return quantized weights and scales
    return w_q, scale.astype(jnp.float32)


def dequantize_weight_per_channel(
    w_q: at.Array,  # Can be int8 or int16
    scale: at.Float[at.Array, "..."],
) -> at.Float[at.Array, "..."]:
    """Dequantize a quantized weight tensor back to float.
    
    Args:
        w_q: Quantized weight tensor (int8, int16, etc.).
        scale: Per-channel scale tensor.
    
    Returns:
        Dequantized float32 weight tensor.
    """
    w_f = w_q.astype(jnp.float32)
    return w_f * scale
