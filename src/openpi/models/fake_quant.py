"""Weight-only fake quantization for simulating bitsandbytes quantization."""

import logging
from typing import Literal

import jax.numpy as jnp

logger = logging.getLogger("openpi")


def fake_quant_weight_bnb_style(
    w: jnp.ndarray,
    num_bits: int = 8,
    quant_type: Literal["symmetric", "asymmetric"] = "symmetric",
    axis: int | None = None,
) -> jnp.ndarray:
    """
    Simulate bitsandbytes weight quantization (int8/int4) with fake quantization.
    
    This performs weight-only fake quantization that mimics bitsandbytes behavior:
    1. Quantize float weights to intX (per-tensor or per-channel)
    2. Dequantize back to float (simulating the quantization error)
    
    The quantized weights maintain their original shape and dtype, but contain
    discrete values as if they had been quantized and dequantized.
    
    Args:
        w: Weight tensor to quantize (any shape)
        num_bits: Bit width for quantization (4 or 8)
        quant_type: "symmetric" (zero-point at 0) or "asymmetric" (learned zero-point)
        axis: Quantization axis for per-channel quantization. If None, uses per-tensor.
              For typical weight matrices [out_features, in_features], use axis=0 for
              per-output-channel quantization (matching bitsandbytes default).
    
    Returns:
        Fake-quantized weight tensor (same shape and dtype as input)
    
    Note:
        This follows bitsandbytes conventions:
        - int8: Uses symmetric quantization by default (range [-127, 127])
        - int4: Uses symmetric quantization (range [-7, 7], reserving -8 for special values)
        - Per-channel quantization is performed along the output dimension (axis=0)
        
        To avoid GPU OOM, computation is performed on CPU using numpy.
    """
    import numpy as np
    import jax
    
    if num_bits not in [4, 8]:
        raise ValueError(f"Only 4-bit and 8-bit quantization supported, got {num_bits}")
    
    original_dtype = w.dtype
    original_shape = w.shape
    
    # Move to CPU and convert to numpy for quantization to avoid GPU OOM
    w_np = np.array(w)
    w_float = w_np.astype(np.float32)
    
    # Determine quantization range
    # For int8: [-127, 127] (symmetric), leaving -128 as special value
    # For int4: [-7, 7] (symmetric), leaving -8 as special value
    if num_bits == 8:
        qmin, qmax = -127.0, 127.0
    else:  # 4-bit
        qmin, qmax = -7.0, 7.0
    
    # Compute scale (and zero-point for asymmetric)
    if axis is None:
        # Per-tensor quantization
        if quant_type == "symmetric":
            # Symmetric: scale based on max absolute value
            abs_max = max(np.abs(w_float).max(), 1e-8)
            scale = abs_max / qmax
            zero_point = 0.0
        else:
            # Asymmetric: scale based on min/max range
            w_min = w_float.min()
            w_max = w_float.max()
            scale = (w_max - w_min) / (qmax - qmin)
            scale = max(scale, 1e-8)
            zero_point = qmin - w_min / scale
    else:
        # Per-channel quantization
        # Keep all dims except the quantization axis
        reduce_axes = tuple(i for i in range(w_float.ndim) if i != axis)
        
        if quant_type == "symmetric":
            abs_max = np.max(np.abs(w_float), axis=reduce_axes, keepdims=True)
            abs_max = np.maximum(abs_max, 1e-8)
            scale = abs_max / qmax
            zero_point = 0.0
        else:
            w_min = np.min(w_float, axis=reduce_axes, keepdims=True)
            w_max = np.max(w_float, axis=reduce_axes, keepdims=True)
            scale = (w_max - w_min) / (qmax - qmin)
            scale = np.maximum(scale, 1e-8)
            zero_point = qmin - w_min / scale
    
    # Quantize: float -> int
    w_int = np.round(w_float / scale + zero_point)
    w_int = np.clip(w_int, qmin, qmax)
    
    # Dequantize: int -> float (this is the "fake" part - we stay in float)
    w_dequant = (w_int - zero_point) * scale
    
    # Convert back to JAX array with original dtype
    result = jnp.array(w_dequant.astype(np.dtype(original_dtype)))
    
    # Ensure result has correct shape
    assert result.shape == original_shape, f"Shape mismatch: {result.shape} vs {original_shape}"
    
    return result


def fake_quant_paligemma_llm_mlp_params_inplace(
    params: dict,
    num_bits: int = 8,
    quant_type: Literal["symmetric", "asymmetric"] = "symmetric",
    per_channel: bool = True,
) -> int:
    """
    Apply fake quantization to PaliGemma LLM MLP weights in-place.
    
    This function traverses the parameter tree and applies fake quantization only to
    MLP (feed-forward) weights in the LLM, specifically:
    - PaliGemma/llm/layers/mlp/gating_einsum
    - PaliGemma/llm/layers/mlp/linear
    - PaliGemma/llm/layers/mlp_1/gating_einsum (action expert)
    - PaliGemma/llm/layers/mlp_1/linear (action expert)
    
    Other parameters (attention, embeddings, norms, vision, action projections) are not modified.
    
    Args:
        params: Parameter dictionary (will be modified in-place)
        num_bits: Bit width for quantization (4 or 8)
        quant_type: "symmetric" or "asymmetric" quantization
        per_channel: If True, use per-channel quantization (axis=0 for typical weight matrices)
    
    Returns:
        Number of tensors that were quantized
    """
    count = 0
    
    def _traverse_and_quantize(tree, path=""):
        """Recursively traverse parameter tree and quantize MLP weights."""
        nonlocal count
        
        if isinstance(tree, dict):
            for key, value in tree.items():
                current_path = f"{path}/{key}" if path else key
                
                # Check if this is an MLP weight we should quantize
                should_quantize = False
                
                # Match patterns for LLM MLP weights
                # The actual structure after bridge is: PaliGemma/llm/layers/{mlp,mlp_1}/{gating_einsum,linear}
                if "PaliGemma" in current_path and "llm" in current_path:
                    if "layers" in current_path and ("mlp" in current_path or "mlp_1" in current_path):
                        if key in ["gating_einsum", "linear"]:
                            should_quantize = True
                
                if should_quantize and isinstance(value, jnp.ndarray):
                    logger.info(f"Fake quantizing: {current_path} (shape={value.shape}, dtype={value.dtype})")
                    
                    # Determine axis for per-channel quantization
                    # For gating_einsum: shape is [2, features, hidden_dim] or [L, 2, H, I]
                    # For linear: shape is [hidden_dim, features] or [L, I, H]
                    # We want to quantize along the output dimension
                    axis = 0 if per_channel else None
                    
                    # Special handling for gating_einsum which has leading dimensions
                    if key == "gating_einsum" and value.ndim > 2:
                        # For scanned layers: shape is [L, 2, features, hidden] 
                        # We quantize per output channel (last dim), but need to handle the structure
                        # For now, treat it as per-tensor or use axis=-2 (features dimension)
                        if per_channel:
                            axis = -2  # Quantize along features dimension
                    
                    tree[key] = fake_quant_weight_bnb_style(
                        value, 
                        num_bits=num_bits,
                        quant_type=quant_type,
                        axis=axis
                    )
                    count += 1
                else:
                    # Recursively process nested dictionaries
                    _traverse_and_quantize(value, current_path)
    
    _traverse_and_quantize(params)
    
    logger.info(f"Applied fake quantization to {count} MLP weight tensors")
    return count


def apply_fake_quant_after_loading(
    params: dict,
    enable: bool = False,
    num_bits: int = 8,
    quant_type: Literal["symmetric", "asymmetric"] = "symmetric",
    per_channel: bool = True,
) -> dict:
    """
    Convenience function to apply fake quantization after loading model parameters.
    
    This is intended to be called right after restoring parameters from a checkpoint.
    
    Args:
        params: Parameter dictionary from checkpoint
        enable: Whether to apply fake quantization
        num_bits: Bit width (4 or 8)
        quant_type: Quantization type
        per_channel: Use per-channel quantization
    
    Returns:
        Modified parameter dictionary (same object, returned for convenience)
    """
    if enable:
        logger.info(f"Applying {num_bits}-bit fake quantization to LLM MLP weights...")
        num_quantized = fake_quant_paligemma_llm_mlp_params_inplace(
            params,
            num_bits=num_bits,
            quant_type=quant_type,
            per_channel=per_channel,
        )
        logger.info(f"Fake quantization complete: {num_quantized} tensors modified")
    else:
        logger.info("Fake quantization disabled")
    
    return params
