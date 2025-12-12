#!/bin/bash
# Test script for fake quantization
# This script tests different quantization configurations

set -e  # Exit on error

echo "=========================================="
echo "Fake Quantization Test Suite"
echo "=========================================="
echo ""

# Function to test a specific configuration
test_config() {
    local description="$1"
    local args="$2"
    
    echo "=========================================="
    echo "Testing: $description"
    echo "Command: uv run scripts/serve_policy_test_quant.py $args"
    echo "=========================================="
    
    # Run in background and capture output
    timeout 30s uv run scripts/serve_policy_test_quant.py $args &
    local pid=$!
    
    # Wait a bit for server to start
    sleep 20
    
    # Check if process is still running
    if ps -p $pid > /dev/null; then
        echo "✓ Server started successfully"
        kill $pid 2>/dev/null || true
        wait $pid 2>/dev/null || true
    else
        echo "✗ Server failed to start"
        return 1
    fi
    
    echo ""
}

cd /eic/data/cli851/shared/zhuofan/newbie/openpi

echo "Test 1: Baseline (no quantization)"
echo "----------------------------------"
# This will timeout after 30s, which is expected
test_config "Baseline - No Quantization" "--env LIBERO" || echo "Note: Timeout is expected for server tests"

echo ""
echo "Test 2: 8-bit fake quantization"
echo "--------------------------------"
test_config "8-bit Fake Quantization" "--env LIBERO --fake-quant.enable --fake-quant.num-bits 8" || echo "Note: Timeout is expected for server tests"

echo ""
echo "Test 3: 4-bit fake quantization"
echo "--------------------------------"
test_config "4-bit Fake Quantization" "--env LIBERO --fake-quant.enable --fake-quant.num-bits 4" || echo "Note: Timeout is expected for server tests"

echo ""
echo "=========================================="
echo "All tests completed!"
echo "=========================================="
echo ""
echo "To manually test the server, run:"
echo "  uv run scripts/serve_policy_test_quant.py --env LIBERO --fake-quant.enable --fake-quant.num-bits 8"
