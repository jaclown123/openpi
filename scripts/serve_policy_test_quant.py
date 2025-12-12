"""
Test script for serving policy with fake quantization enabled.

This is a modified version of serve_policy.py that adds support for testing
fake quantization of LLM MLP weights.

Usage:
    # Test with 8-bit fake quantization
    uv run scripts/serve_policy_test_quant.py --env LIBERO --fake-quant.enable --fake-quant.num-bits 8
    
    # Test with 4-bit fake quantization
    uv run scripts/serve_policy_test_quant.py --env LIBERO --fake-quant.enable --fake-quant.num-bits 4
    
    # Test without fake quantization (baseline)
    uv run scripts/serve_policy_test_quant.py --env LIBERO
"""

import dataclasses
import enum
import logging
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config
from openpi.models.pi0_config import FakeQuantConfig


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class FakeQuantArgs:
    """Arguments for fake quantization."""
    
    # Enable fake quantization for LLM MLP weights
    enable: bool = False
    
    # Number of bits for quantization (4 or 8)
    num_bits: int = 8
    
    # Quantization type: "symmetric" or "asymmetric"
    quant_type: str = "symmetric"
    
    # Use per-channel quantization (more accurate)
    per_channel: bool = True


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)
    
    # Fake quantization configuration for testing
    fake_quant: FakeQuantArgs = dataclasses.field(default_factory=FakeQuantArgs)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None, fake_quant_args: FakeQuantArgs | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        # Load the training config
        train_config = _config.get_config(checkpoint.config)
        
        # Apply fake quantization config if enabled
        if fake_quant_args and fake_quant_args.enable:
            logging.info("=" * 80)
            logging.info("FAKE QUANTIZATION ENABLED")
            logging.info("=" * 80)
            logging.info(f"  Num bits: {fake_quant_args.num_bits}")
            logging.info(f"  Quant type: {fake_quant_args.quant_type}")
            logging.info(f"  Per-channel: {fake_quant_args.per_channel}")
            logging.info("=" * 80)
            
            # Create FakeQuantConfig and inject into model config (use replace for frozen dataclass)
            new_model_config = dataclasses.replace(
                train_config.model,
                fake_quant_config=FakeQuantConfig(
                    enable=True,
                    num_bits=fake_quant_args.num_bits,
                    quant_type=fake_quant_args.quant_type,
                    per_channel=fake_quant_args.per_channel,
                )
            )
            train_config = dataclasses.replace(train_config, model=new_model_config)
        else:
            logging.info("Fake quantization: DISABLED (baseline)")
        
        return _policy_config.create_trained_policy(
            train_config, checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            # Load the training config
            train_config = _config.get_config(args.policy.config)
            
            # Apply fake quantization config if enabled
            if args.fake_quant.enable:
                logging.info("=" * 80)
                logging.info("FAKE QUANTIZATION ENABLED")
                logging.info("=" * 80)
                logging.info(f"  Num bits: {args.fake_quant.num_bits}")
                logging.info(f"  Quant type: {args.fake_quant.quant_type}")
                logging.info(f"  Per-channel: {args.fake_quant.per_channel}")
                logging.info("=" * 80)
                
                # Use replace for frozen dataclass
                new_model_config = dataclasses.replace(
                    train_config.model,
                    fake_quant_config=FakeQuantConfig(
                        enable=True,
                        num_bits=args.fake_quant.num_bits,
                        quant_type=args.fake_quant.quant_type,
                        per_channel=args.fake_quant.per_channel,
                    )
                )
                train_config = dataclasses.replace(train_config, model=new_model_config)
            else:
                logging.info("Fake quantization: DISABLED (baseline)")
            
            return _policy_config.create_trained_policy(
                train_config, args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt, fake_quant_args=args.fake_quant)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
