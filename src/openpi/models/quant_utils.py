"""Utilities for converting float checkpoint parameters to quantized format.

This module provides tools to transform parameter trees from float format
(used in original checkpoints) to quantized format (int8 + scales) used by
QuantLinear layers.
"""

from collections.abc import Mapping
import logging
from typing import Any

import jax
import jax.numpy as jnp

from openpi.models.quantization import QuantConfig, quantize_weight_per_channel

logger = logging.getLogger("openpi")


def get_from_pytree(tree: dict[str, Any], path: list[str]) -> Any:
    """Get a value from a nested dict by following a path.
    
    Args:
        tree: Nested dictionary (pytree in dict form).
        path: List of keys to follow.
    
    Returns:
        The value at the specified path.
    
    Raises:
        KeyError: If the path does not exist.
    
    Example:
        >>> tree = {"a": {"b": {"c": 42}}}
        >>> get_from_pytree(tree, ["a", "b", "c"])
        42
    """
    node = tree
    for key in path:
        if not isinstance(node, Mapping):
            raise KeyError(f"Path {path} is not valid, hit non-mapping at {key}")
        node = node[key]
    return node


def has_in_pytree(tree: dict[str, Any], path: list[str]) -> bool:
    """Check if a path exists in a nested dict.
    
    Args:
        tree: Nested dictionary.
        path: List of keys to check.
    
    Returns:
        True if the path exists, False otherwise.
    """
    try:
        get_from_pytree(tree, path)
        return True
    except KeyError:
        return False


def set_in_pytree(tree: dict[str, Any], path: list[str], value: Any) -> dict[str, Any]:
    """Set a value in a nested dict by path (creates a modified copy).
    
    Args:
        tree: Nested dictionary.
        path: List of keys to follow.
        value: Value to set.
    
    Returns:
        A new dict with the value set at the specified path.
    """
    if not path:
        return value
    
    # Create a shallow copy
    result = dict(tree)
    
    if len(path) == 1:
        result[path[0]] = value
        return result
    
    # Recursively set in nested dict
    key = path[0]
    if key not in result:
        result[key] = {}
    result[key] = set_in_pytree(result[key], path[1:], value)
    return result


def _collect_paths(tree: dict[str, Any], prefix: list[str] | None = None) -> list[tuple[list[str], Any]]:
    """Collect all leaf paths and values from a nested dict.
    
    Args:
        tree: Nested dictionary.
        prefix: Current path prefix (used internally for recursion).
    
    Returns:
        List of (path, value) tuples for all leaves.
    """
    if prefix is None:
        prefix = []
    
    result = []
    
    if not isinstance(tree, Mapping):
        # Leaf node
        return [(prefix, tree)]
    
    for key, value in tree.items():
        result.extend(_collect_paths(value, prefix + [key]))
    
    return result


def build_quantized_params(
    state_tree: dict[str, Any],
    ckpt_tree: dict[str, Any],
    qcfg: QuantConfig,
) -> dict[str, Any]:
    """Build a quantized parameter tree from a float checkpoint.
    
    This function transforms a checkpoint with float weights into a new parameter
    tree with quantized weights (int8 + scales) matching the structure expected
    by a model with QuantLinear layers.
    
    The transformation logic:
    1. For parameters named "w_q": quantize the corresponding "kernel" from checkpoint
    2. For parameters named "w_scale": use the scale from quantization
    3. For other parameters: copy directly from checkpoint if available
    
    Args:
        state_tree: Target parameter tree structure (from quantized model).
        ckpt_tree: Source parameter tree (from float checkpoint).
        qcfg: Quantization configuration.
    
    Returns:
        A new parameter tree with quantized weights matching state_tree structure.
    
    Example:
        >>> state_tree = {"layer": {"w_q": jnp.zeros((10, 5), jnp.int8),
        ...                          "w_scale": jnp.zeros((10, 1))}}
        >>> ckpt_tree = {"layer": {"kernel": jnp.ones((10, 5))}}
        >>> qcfg = QuantConfig(enable=True)
        >>> result = build_quantized_params(state_tree, ckpt_tree, qcfg)
    """
    logger.info("Building quantized parameter tree from float checkpoint...")
    
    # Collect all paths in the state tree
    paths_and_values = _collect_paths(state_tree)
    
    # Cache for quantization results (to avoid quantizing same weight twice)
    quant_cache: dict[tuple[str, ...], tuple[jnp.ndarray, jnp.ndarray]] = {}
    
    # Build result tree
    result = {}
    
    stats = {"quantized": 0, "copied": 0, "kept_init": 0}
    
    for path, state_leaf in paths_and_values:
        if not isinstance(state_leaf, jnp.ndarray):
            # Non-array leaf, copy as-is
            result = set_in_pytree(result, path, state_leaf)
            continue
        
        param_name = path[-1]
        
        # Handle quantized weight parameters
        if param_name == "w_q":
            # Look for corresponding "kernel" in checkpoint
            kernel_path = path[:-1] + ["kernel"]
            kernel_key = tuple(kernel_path)
            
            try:
                w_fp = get_from_pytree(ckpt_tree, kernel_path)
                
                # Quantize (or retrieve from cache)
                if kernel_key not in quant_cache:
                    w_q, w_scale = quantize_weight_per_channel(
                        w_fp,
                        num_bits=qcfg.num_bits,
                        axis=qcfg.per_channel_axis,
                    )
                    quant_cache[kernel_key] = (w_q, w_scale)
                    logger.debug(f"Quantized weight at path: {'/'.join(kernel_path)}")
                else:
                    w_q, w_scale = quant_cache[kernel_key]
                
                result = set_in_pytree(result, path, w_q.astype(state_leaf.dtype))
                stats["quantized"] += 1
                
            except KeyError:
                logger.warning(f"Could not find kernel at {'/'.join(kernel_path)}, keeping initialized value")
                result = set_in_pytree(result, path, state_leaf)
                stats["kept_init"] += 1
            
            continue
        
        # Handle scale parameters
        if param_name == "w_scale":
            # Look for corresponding "kernel" in checkpoint
            kernel_path = path[:-1] + ["kernel"]
            kernel_key = tuple(kernel_path)
            
            try:
                # Get or compute scale
                if kernel_key not in quant_cache:
                    w_fp = get_from_pytree(ckpt_tree, kernel_path)
                    w_q, w_scale = quantize_weight_per_channel(
                        w_fp,
                        num_bits=qcfg.num_bits,
                        axis=qcfg.per_channel_axis,
                    )
                    quant_cache[kernel_key] = (w_q, w_scale)
                else:
                    w_q, w_scale = quant_cache[kernel_key]
                
                result = set_in_pytree(result, path, w_scale.astype(state_leaf.dtype))
                
            except KeyError:
                logger.warning(f"Could not find kernel at {'/'.join(kernel_path)}, keeping initialized scale")
                result = set_in_pytree(result, path, state_leaf)
                stats["kept_init"] += 1
            
            continue
        
        # Handle regular parameters (bias, LayerNorm, etc.)
        try:
            src_leaf = get_from_pytree(ckpt_tree, path)
            # Copy with dtype conversion if needed
            result = set_in_pytree(result, path, src_leaf.astype(state_leaf.dtype))
            stats["copied"] += 1
        except KeyError:
            # Parameter not in checkpoint, keep initialized value
            logger.debug(f"Parameter {'/'.join(path)} not found in checkpoint, keeping initialized value")
            result = set_in_pytree(result, path, state_leaf)
            stats["kept_init"] += 1
    
    logger.info(f"Quantization complete: {stats['quantized']} params quantized, "
                f"{stats['copied']} params copied, {stats['kept_init']} params kept initialized")
    
    return result
