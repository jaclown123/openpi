#!/usr/bin/env python3
"""
Quick test to verify fake quantization is working when loading a model.
This script loads the model with and without fake quantization and reports success.
"""

import logging
import sys
import gc

import jax

from openpi.training import config as _config
from openpi.policies import policy_config as _policy_config
from openpi.models.pi0_config import FakeQuantConfig

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def clear_jax_cache():
    """Clear JAX cache and Python garbage to free GPU memory."""
    # Clear JAX compilation cache
    jax.clear_caches()
    # Force Python garbage collection
    gc.collect()
    logger.info("Cleared JAX cache and ran garbage collection")


def test_load_without_quant():
    """Test loading model without fake quantization (baseline)."""
    logger.info("=" * 80)
    logger.info("TEST 1: Loading model WITHOUT fake quantization")
    logger.info("=" * 80)
    
    try:
        train_config = _config.get_config("pi05_libero")
        checkpoint_dir = "gs://openpi-assets/checkpoints/pi05_libero"
        
        logger.info(f"Loading from: {checkpoint_dir}")
        policy = _policy_config.create_trained_policy(train_config, checkpoint_dir)
        
        logger.info("✓ Model loaded successfully (baseline)")
        
        # Clean up to free GPU memory
        del policy
        clear_jax_cache()
        
        return True
    except Exception as e:
        logger.error(f"✗ Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_load_with_8bit_quant():
    """Test loading model with 8-bit fake quantization."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("TEST 2: Loading model WITH 8-bit fake quantization")
    logger.info("=" * 80)
    
    try:
        import dataclasses
        train_config = _config.get_config("pi05_libero")
        checkpoint_dir = "gs://openpi-assets/checkpoints/pi05_libero"
        
        # Enable fake quantization (use replace for frozen dataclass)
        new_model_config = dataclasses.replace(
            train_config.model,
            fake_quant_config=FakeQuantConfig(
                enable=True,
                num_bits=8,
                quant_type="symmetric",
                per_channel=True,
            )
        )
        train_config = dataclasses.replace(train_config, model=new_model_config)
        
        logger.info(f"Loading from: {checkpoint_dir}")
        logger.info("Fake quantization config:")
        logger.info(f"  - num_bits: 8")
        logger.info(f"  - quant_type: symmetric")
        logger.info(f"  - per_channel: True")
        
        policy = _policy_config.create_trained_policy(train_config, checkpoint_dir)
        
        logger.info("✓ Model loaded successfully with 8-bit fake quantization")
        
        # Clean up to free GPU memory
        del policy
        clear_jax_cache()
        
        return True
    except Exception as e:
        logger.error(f"✗ Failed to load model with fake quantization: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_load_with_4bit_quant():
    """Test loading model with 4-bit fake quantization."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("TEST 3: Loading model WITH 4-bit fake quantization")
    logger.info("=" * 80)
    
    try:
        import dataclasses
        train_config = _config.get_config("pi05_libero")
        checkpoint_dir = "gs://openpi-assets/checkpoints/pi05_libero"
        
        # Enable fake quantization (use replace for frozen dataclass)
        new_model_config = dataclasses.replace(
            train_config.model,
            fake_quant_config=FakeQuantConfig(
                enable=True,
                num_bits=4,
                quant_type="symmetric",
                per_channel=True,
            )
        )
        train_config = dataclasses.replace(train_config, model=new_model_config)
        
        logger.info(f"Loading from: {checkpoint_dir}")
        logger.info("Fake quantization config:")
        logger.info(f"  - num_bits: 4")
        logger.info(f"  - quant_type: symmetric")
        logger.info(f"  - per_channel: True")
        
        policy = _policy_config.create_trained_policy(train_config, checkpoint_dir)
        
        logger.info("✓ Model loaded successfully with 4-bit fake quantization")
        
        # Clean up to free GPU memory
        del policy
        clear_jax_cache()
        
        return True
    except Exception as e:
        logger.error(f"✗ Failed to load model with fake quantization: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    logger.info("Starting fake quantization tests...")
    logger.info("")
    
    results = []
    
    # Test 1: Baseline (no quantization)
    results.append(("Baseline (no quant)", test_load_without_quant()))
    
    # Test 2: 8-bit fake quantization
    results.append(("8-bit fake quant", test_load_with_8bit_quant()))
    
    # Test 3: 4-bit fake quantization
    results.append(("4-bit fake quant", test_load_with_4bit_quant()))
    
    # Summary
    logger.info("")
    logger.info("=" * 80)
    logger.info("TEST SUMMARY")
    logger.info("=" * 80)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{status}: {test_name}")
        if not passed:
            all_passed = False
    
    logger.info("=" * 80)
    
    if all_passed:
        logger.info("All tests passed! 🎉")
        return 0
    else:
        logger.error("Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
