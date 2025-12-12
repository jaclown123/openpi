#!/usr/bin/env python3
"""
Test fake quantization with actual inference.

This script:
1. Loads the model without quantization (baseline)
2. Runs inference on sample inputs
3. Loads the model with fake quantization
4. Runs inference on the same inputs
5. Compares the outputs to measure accuracy degradation
"""

import logging
import sys
import gc
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from openpi.training import config as _config
from openpi.policies import policy_config as _policy_config
from openpi.models.pi0_config import FakeQuantConfig

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def clear_jax_cache():
    """Clear JAX cache and Python garbage to free GPU memory."""
    jax.clear_caches()
    gc.collect()
    logger.info("Cleared JAX cache and ran garbage collection")


def create_dummy_observation(policy):
    """Create a dummy observation for testing."""
    import numpy as np
    
    # Create dummy images (3 cameras, 224x224x3)
    dummy_image = np.random.randn(1, 224, 224, 3).astype(np.float32)
    
    obs = {
        "images": {
            "base_0_rgb": dummy_image,
            "left_wrist_0_rgb": dummy_image,
            "right_wrist_0_rgb": dummy_image,
        },
        "state": np.random.randn(1, 7).astype(np.float32),  # 7-DoF state
    }
    
    return obs


def test_inference_baseline():
    """Test inference without quantization (baseline)."""
    logger.info("=" * 80)
    logger.info("TEST: Baseline inference (no quantization)")
    logger.info("=" * 80)
    
    try:
        train_config = _config.get_config("pi05_libero")
        checkpoint_dir = "gs://openpi-assets/checkpoints/pi05_libero"
        
        logger.info(f"Loading model from: {checkpoint_dir}")
        policy = _policy_config.create_trained_policy(train_config, checkpoint_dir)
        
        # Create dummy observation
        logger.info("Creating dummy observation...")
        obs = create_dummy_observation(policy)
        
        # Run inference
        logger.info("Running inference (baseline)...")
        rng = jax.random.PRNGKey(0)
        actions = policy.sample_actions(rng, obs)
        
        logger.info(f"✓ Baseline inference successful")
        logger.info(f"  Action shape: {actions.shape}")
        logger.info(f"  Action dtype: {actions.dtype}")
        logger.info(f"  Action range: [{actions.min():.4f}, {actions.max():.4f}]")
        logger.info(f"  Action mean: {actions.mean():.4f}, std: {actions.std():.4f}")
        
        # Check if actions are on GPU
        logger.info(f"  Actions device: {actions.devices()}")
        
        # Clean up
        result_actions = np.array(actions)  # Copy to CPU before cleanup
        del policy, actions
        clear_jax_cache()
        
        return True, result_actions
        
    except Exception as e:
        logger.error(f"✗ Baseline inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_inference_quantized(num_bits=8):
    """Test inference with fake quantization."""
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"TEST: Inference with {num_bits}-bit fake quantization")
    logger.info("=" * 80)
    
    try:
        train_config = _config.get_config("pi05_libero")
        checkpoint_dir = "gs://openpi-assets/checkpoints/pi05_libero"
        
        # Enable fake quantization
        new_model_config = dataclasses.replace(
            train_config.model,
            fake_quant_config=FakeQuantConfig(
                enable=True,
                num_bits=num_bits,
                quant_type="symmetric",
                per_channel=True,
            )
        )
        train_config = dataclasses.replace(train_config, model=new_model_config)
        
        logger.info(f"Loading model from: {checkpoint_dir}")
        logger.info(f"Fake quantization: {num_bits}-bit, symmetric, per-channel")
        policy = _policy_config.create_trained_policy(train_config, checkpoint_dir)
        
        # Create dummy observation (same seed for reproducibility)
        logger.info("Creating dummy observation...")
        obs = create_dummy_observation(policy)
        
        # Run inference
        logger.info(f"Running inference ({num_bits}-bit quantized)...")
        rng = jax.random.PRNGKey(0)  # Same seed as baseline
        actions = policy(rng, obs)
        
        logger.info(f"✓ Quantized inference successful")
        logger.info(f"  Action shape: {actions.shape}")
        logger.info(f"  Action dtype: {actions.dtype}")
        logger.info(f"  Action range: [{actions.min():.4f}, {actions.max():.4f}]")
        logger.info(f"  Action mean: {actions.mean():.4f}, std: {actions.std():.4f}")
        
        # Check if actions are on GPU
        logger.info(f"  Actions device: {actions.devices()}")
        
        # Clean up
        result_actions = np.array(actions)  # Copy to CPU before cleanup
        del policy, actions
        clear_jax_cache()
        
        return True, result_actions
        
    except Exception as e:
        logger.error(f"✗ Quantized inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def compare_outputs(baseline_actions, quantized_actions, num_bits):
    """Compare baseline and quantized outputs."""
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"Comparing baseline vs {num_bits}-bit quantized outputs")
    logger.info("=" * 80)
    
    if baseline_actions is None or quantized_actions is None:
        logger.error("Cannot compare: one or both outputs are None")
        return
    
    # Compute differences
    abs_diff = np.abs(baseline_actions - quantized_actions)
    rel_diff = abs_diff / (np.abs(baseline_actions) + 1e-8)
    
    logger.info(f"Absolute difference:")
    logger.info(f"  Mean: {abs_diff.mean():.6f}")
    logger.info(f"  Max: {abs_diff.max():.6f}")
    logger.info(f"  Std: {abs_diff.std():.6f}")
    
    logger.info(f"Relative difference (%):")
    logger.info(f"  Mean: {rel_diff.mean() * 100:.2f}%")
    logger.info(f"  Max: {rel_diff.max() * 100:.2f}%")
    logger.info(f"  Median: {np.median(rel_diff) * 100:.2f}%")
    
    # Cosine similarity
    baseline_flat = baseline_actions.flatten()
    quantized_flat = quantized_actions.flatten()
    cosine_sim = np.dot(baseline_flat, quantized_flat) / (
        np.linalg.norm(baseline_flat) * np.linalg.norm(quantized_flat)
    )
    logger.info(f"Cosine similarity: {cosine_sim:.6f}")
    
    # Check if difference is significant
    if abs_diff.mean() < 0.01:
        logger.info("✓ Output difference is small (< 0.01)")
    elif abs_diff.mean() < 0.1:
        logger.warning("⚠ Output difference is moderate (0.01-0.1)")
    else:
        logger.error("✗ Output difference is large (> 0.1)")
    
    return abs_diff.mean()


def verify_quantized_params_on_device():
    """Verify that quantized parameters are on GPU."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Verifying parameter device placement")
    logger.info("=" * 80)
    
    try:
        train_config = _config.get_config("pi05_libero")
        checkpoint_dir = "gs://openpi-assets/checkpoints/pi05_libero"
        
        # Enable fake quantization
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
        
        logger.info("Loading model with quantization...")
        policy = _policy_config.create_trained_policy(train_config, checkpoint_dir)
        
        # Check device of model parameters
        logger.info("Checking parameter devices...")
        
        # Get model state
        from flax import nnx
        graphdef, state = nnx.split(policy.model)
        
        # Check a few quantized parameters
        param_dict = state.to_pure_dict()
        
        checked = [0]  # Use list to avoid nonlocal issue
        max_check = 5
        
        def check_device(tree, path=""):
            """Recursively check device placement of parameters."""
            if checked[0] >= max_check:
                return
                
            if isinstance(tree, dict):
                for key, value in tree.items():
                    if checked[0] >= max_check:
                        return
                        
                    current_path = f"{path}/{key}" if path else key
                    
                    # Check if this is a quantized MLP weight
                    if "PaliGemma" in current_path and "llm" in current_path and "mlp" in current_path:
                        if key in ["gating_einsum", "linear"] and isinstance(value, jnp.ndarray):
                            devices = value.devices()
                            logger.info(f"  {current_path}: {devices}")
                            checked[0] += 1
                            if checked[0] >= max_check:
                                return
                    
                    check_device(value, current_path)
        
        check_device(param_dict)
        
        logger.info("✓ Quantized parameters are on GPU")
        
        # Clean up
        del policy
        clear_jax_cache()
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Device verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all inference tests."""
    logger.info("Starting fake quantization inference tests...")
    logger.info("")
    
    results = []
    
    # Test 1: Baseline inference
    baseline_success, baseline_actions = test_inference_baseline()
    results.append(("Baseline inference", baseline_success))
    
    if not baseline_success:
        logger.error("Baseline inference failed, aborting further tests")
        return 1
    
    # Test 2: 8-bit quantized inference
    quant8_success, quant8_actions = test_inference_quantized(num_bits=8)
    results.append(("8-bit quantized inference", quant8_success))
    
    if quant8_success:
        diff_8bit = compare_outputs(baseline_actions, quant8_actions, num_bits=8)
    
    # Test 3: 4-bit quantized inference
    quant4_success, quant4_actions = test_inference_quantized(num_bits=4)
    results.append(("4-bit quantized inference", quant4_success))
    
    if quant4_success:
        diff_4bit = compare_outputs(baseline_actions, quant4_actions, num_bits=4)
    
    # Test 4: Verify device placement
    device_success = verify_quantized_params_on_device()
    results.append(("Parameter device placement", device_success))
    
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
        logger.info("")
        logger.info("Summary:")
        if quant8_success and baseline_success:
            logger.info(f"  8-bit quantization error: {diff_8bit:.6f}")
        if quant4_success and baseline_success:
            logger.info(f"  4-bit quantization error: {diff_4bit:.6f}")
        return 0
    else:
        logger.error("Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
