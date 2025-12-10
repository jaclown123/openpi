"""Quantized Linear layer for weight-only quantization in Flax NNX.

This module provides a drop-in replacement for nnx.Linear that stores weights
in quantized format (int4/int8/int16) with per-channel scales.
"""

import flax.nnx as nnx
import jax.numpy as jnp

import openpi.shared.array_typing as at
from openpi.models.quantization import quantize_weight_per_channel, dequantize_weight_per_channel


class QuantLinear(nnx.Module):
    """Weight-only quantized linear layer.
    
    This layer is a drop-in replacement for nnx.Linear that stores weights in
    quantized format (int4/int8/int16) with per-channel scales. During forward 
    pass, weights are dequantized on-the-fly.
    
    Attributes:
        in_features: Number of input features.
        out_features: Number of output features.
        use_bias: Whether to use bias.
        num_bits: Number of bits for quantization (4, 8, or 16).
        w_q: Quantized weights (int8 or int16), shape [out_features, in_features].
        w_scale: Per-channel scales, shape [out_features, 1].
        bias: Bias term (optional), shape [out_features].
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rngs: nnx.Rngs,
        use_bias: bool = True,
        num_bits: int = 8,
        kernel_init: nnx.initializers.Initializer = nnx.initializers.lecun_normal(),
        bias_init: nnx.initializers.Initializer = nnx.initializers.zeros_init(),
    ):
        """Initialize a quantized linear layer.
        
        Args:
            in_features: Number of input features.
            out_features: Number of output features.
            rngs: Random number generators.
            use_bias: Whether to use bias.
            num_bits: Number of bits for quantization (4, 8, or 16).
            kernel_init: Kernel initializer (applied before quantization).
            bias_init: Bias initializer.
        """
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = use_bias
        self.num_bits = num_bits

        # Initialize with float weights, then immediately quantize
        # This ensures the shape is correct during model creation
        w_init = kernel_init(rngs.params(), (out_features, in_features))
        w_q, w_scale = quantize_weight_per_channel(
            w_init, num_bits=num_bits, axis=0  # axis=0: per output channel
        )
        
        # Store quantized weights and scales as model parameters
        self.w_q = nnx.Param(w_q)
        self.w_scale = nnx.Param(w_scale)

        if use_bias:
            self.bias = nnx.Param(bias_init(rngs.params(), (out_features,)))
        else:
            self.bias = None

    def __call__(self, x: at.Float[at.Array, "... in_"]) -> at.Float[at.Array, "... out"]:
        """Forward pass with on-the-fly weight dequantization.
        
        Args:
            x: Input tensor, shape [..., in_features].
        
        Returns:
            Output tensor, shape [..., out_features].
        """
        # Dequantize weights: w_fp = w_q * scale
        w_fp = dequantize_weight_per_channel(self.w_q.value, self.w_scale.value)
        
        # Standard linear transformation: y = x @ w^T
        y = x @ w_fp.T

        if self.bias is not None:
            y = y + self.bias.value

        return y

    @classmethod
    def from_linear(cls, linear: nnx.Linear, num_bits: int = 8) -> "QuantLinear":
        """Convert an existing nnx.Linear layer to QuantLinear.
        
        This is useful for converting pre-trained models.
        
        Args:
            linear: An existing nnx.Linear layer.
            num_bits: Number of bits for quantization (4, 8, or 16).
        
        Returns:
            A new QuantLinear layer with quantized weights from the input layer.
        """
        # Create a dummy rngs (won't be used since we're replacing params)
        import jax
        rngs = nnx.Rngs(0)
        
        # Create quantized layer with same dimensions
        quant_linear = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rngs=rngs,
            use_bias=linear.bias is not None,
            num_bits=num_bits,
        )
        
        # Quantize the original weights
        w_q, w_scale = quantize_weight_per_channel(
            linear.kernel.value, num_bits=num_bits, axis=0
        )
        quant_linear.w_q.value = w_q
        quant_linear.w_scale.value = w_scale
        
        # Copy bias if present
        if linear.bias is not None:
            quant_linear.bias.value = linear.bias.value
        
        return quant_linear
