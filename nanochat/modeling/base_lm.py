

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn

from nanochat.modeling.gpt_config import LegacyGPTConfig
from nanochat.train.optim import DistMuonAdamW, MuonAdamW


class BaseLM(nn.Module, ABC):
    """
    Parent class for causal LMs used with ``base_train``, checkpoints, and inference.

    Inherit from this when adding a new architecture so callers can type-hint
    ``BaseLM`` and optionally ``isinstance(model, BaseLM)`` without importing a
    concrete implementation.
    """

    config: LegacyGPTConfig

    @abstractmethod
    def init_weights(self) -> None:
        """Initialize parameters after ``to_empty`` / meta init."""

    @abstractmethod
    def get_device(self) -> torch.device:
        """Device where model parameters live."""

    @abstractmethod
    def estimate_flops(self) -> int:
        """Estimated FLOPs per token (forward + backward) for scaling-law math."""

    @abstractmethod
    def num_scaling_params(self) -> dict[str, int]:
        """Parameter counts by group for scaling-law / muP analysis."""

    @abstractmethod
    def setup_optimizer(
        self,
        unembedding_lr: float = 0.004,
        embedding_lr: float = 0.2,
        matrix_lr: float = 0.02,
        weight_decay: float = 0.0,
        scalar_lr: float = 0.5,
    ) -> MuonAdamW | DistMuonAdamW:
        """Build MuonAdamW / DistMuonAdamW for this architecture."""

    @abstractmethod
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: Any = None,
        loss_reduction: str = "mean",
    ) -> torch.Tensor:
        """Training loss (if ``targets``) or logits (inference)."""

    @abstractmethod
    def generate(
        self,
        tokens: list[int],
        max_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int = 42,
    ) -> Iterator[int]:
        """Simple greedy / sampled generation (batch size 1)."""


__all__ = ["BaseLM"]
