#!/usr/bin/env python3
"""Unit tests for quantization functionality."""

import jax
import jax.numpy as jnp
from openpi.models.quantization import QuantConfig, quantize_weight_per_channel, dequantize_weight_per_channel

def test_quant_config_patterns():
    """Test pattern matching in QuantConfig"""
    print("Test 1: Pattern matching... ", end="")
    
    # Test 1: Basic patterns
    qcfg = QuantConfig(
        enable=True,
        dtype="int8",
        layer_name_patterns=["*mlp*"]
    )
    assert qcfg.should_quantize_layer("model.mlp.fc1") == True
    assert qcfg.should_quantize_layer("model.embed") == False
    
    # Test 2: Exclusion patterns
    qcfg = QuantConfig(
        enable=True,
        dtype="int8",
        layer_name_patterns=["*"],
        exclude_layer_patterns=["*out*"]
    )
    assert qcfg.should_quantize_layer("model.mlp") == True
    assert qcfg.should_quantize_layer("model.out_proj") == False
    
    # Test 3: Multiple patterns
    qcfg = QuantConfig(
        enable=True,
        dtype="int8",
        layer_name_patterns=["*mlp*", "*proj*"]
    )
    assert qcfg.should_quantize_layer("model.mlp.fc1") == True
    assert qcfg.should_quantize_layer("model.in_proj") == True
    assert qcfg.should_quantize_layer("model.embed") == False
    
    print("✓")

def test_int8_quantization():
    """Test INT8 quantization"""
    print("Test 2: INT8 quantization... ", end="")
    
    # Create a simple weight matrix [out_features, in_features]
    w = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    
    # Quantize per output channel (axis=0 reduces first dimension)
    w_q, scale = quantize_weight_per_channel(w, num_bits=8, axis=0)
    
    # Check types
    assert w_q.dtype == jnp.int8
    assert scale.dtype == jnp.float32
    
    # Check shapes
    assert w_q.shape == w.shape
    # axis=0 means we reduce over first dimension, so scale.shape[0] == 1
    assert scale.shape == (1, w.shape[1])
    
    # Dequantize
    w_deq = dequantize_weight_per_channel(w_q, scale)
    
    # Check reconstruction error is small
    error = jnp.max(jnp.abs(w - w_deq))
    assert error < 0.1, f"Reconstruction error too large: {error}"
    
    print("✓")

def test_int4_quantization():
    """Test INT4 quantization"""
    print("Test 3: INT4 quantization... ", end="")
    
    w = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    
    # Quantize to 4-bit
    w_q, scale = quantize_weight_per_channel(w, num_bits=4, axis=0)
    
    # Check type (stored as int8)
    assert w_q.dtype == jnp.int8
    
    # Check quantized values are in 4-bit range [-7, 7]
    assert jnp.all(w_q >= -7) and jnp.all(w_q <= 7)
    
    # Dequantize
    w_deq = dequantize_weight_per_channel(w_q, scale)
    
    # INT4 has larger error than INT8
    error = jnp.max(jnp.abs(w - w_deq))
    assert error < 0.5, f"Reconstruction error too large: {error}"
    
    print("✓")

def test_int16_quantization():
    """Test INT16 quantization"""
    print("Test 4: INT16 quantization... ", end="")
    
    w = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    
    # Quantize to 16-bit
    w_q, scale = quantize_weight_per_channel(w, num_bits=16, axis=0)
    
    # Check type
    assert w_q.dtype == jnp.int16
    
    # Dequantize
    w_deq = dequantize_weight_per_channel(w_q, scale)
    
    # INT16 should have very small error
    error = jnp.max(jnp.abs(w - w_deq))
    assert error < 0.01, f"Reconstruction error too large: {error}"
    
    print("✓")

def test_dtype_property():
    """Test QuantConfig.num_bits property"""
    print("Test 5: dtype to num_bits conversion... ", end="")
    
    assert QuantConfig(enable=True, dtype="int4").num_bits == 4
    assert QuantConfig(enable=True, dtype="int8").num_bits == 8
    assert QuantConfig(enable=True, dtype="int16").num_bits == 16
    
    print("✓")

def main():
    print("\n" + "="*50)
    print("Running Quantization Unit Tests")
    print("="*50 + "\n")
    
    try:
        test_quant_config_patterns()
        test_int8_quantization()
        test_int4_quantization()
        test_int16_quantization()
        test_dtype_property()
        
        print("\n" + "="*50)
        print("✓ All tests passed!")
        print("="*50 + "\n")
        
        return 0
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())
