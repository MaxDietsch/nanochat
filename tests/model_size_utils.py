"""
Small utility to estimate model parameter count and memory footprint.

Edit `CONFIG` below and run:
    python -m tests.model_size_utils
"""

from __future__ import annotations

import torch

from nanochat.modeling.gpt import LegacyGPT
from nanochat.modeling.gpt_config import LegacyGPTConfig


def _to_gib(n_bytes: float) -> float:
    return n_bytes / (1024**3)


def _build_model_from_config(config: object) -> torch.nn.Module:
    # Intentionally using match/case so new config classes are easy to add.
    match config:
        case LegacyGPTConfig():
            return LegacyGPT(config)
        case _:
            raise TypeError(
                f"Unsupported config type: {type(config).__name__}. "
                "Add a new case in _build_model_from_config."
            )


def main() -> None:
    # Edit this config directly.
    CONFIG = LegacyGPTConfig(
        n_layer=8,
    )

    with torch.device("meta"):
        model = _build_model_from_config(CONFIG)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    fp32_gib = _to_gib(total_params * 4)
    bf16_gib = _to_gib(total_params * 2)

    print(f"Total params:      {total_params:,}")
    print(f"Trainable params:  {trainable_params:,}")
    print("")
    print(f"Config type:       {type(CONFIG).__name__}")
    print(f"Weights (fp32):    {fp32_gib:.3f} GiB")
    print(f"Weights (bf16):    {bf16_gib:.3f} GiB")


if __name__ == "__main__":
    main()
