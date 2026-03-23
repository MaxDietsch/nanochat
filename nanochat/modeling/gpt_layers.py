from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn
from nanochat.modeling.gpt_config import LegacyGPTConfig, has_ve


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))  # note that this will run in bf16, seems ok


class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # input: (*, C_in)  ->  (*, C_out)
        return F.linear(input, self.weight.to(dtype=input.dtype))


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: (B, T, H, D),  cos/sin: (1, T, 1, D//2)  ->  (B, T, H, D)
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = (
        x[..., :d],
        x[..., d:],
    )  # x1,x2: (B, T, H, D//2)  # split up last dim into two halves
    y1 = x1 * cos + x2 * sin  # (B, T, H, D//2)  # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos  # (B, T, H, D//2)
    return torch.cat([y1, y2], 3)  # (B, T, H, D)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: LegacyGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = (
            Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if has_ve(layer_idx, config.n_layer)
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        kv_cache: Any,
    ) -> torch.Tensor:
        # x: (B, T, C),  ve: (B, T, Hkv*D) or None
        # cos_sin: tuple of (1, T, 1, D//2) each,  window_size: (int, int),  kv_cache: KVCache or None
        # ->  (B, T, C)
        B, T, _ = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)  # (B, T, H, D)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)  # (B, T, Hkv, D)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)  # (B, T, Hkv, D)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None and self.ve_gate is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)  # (B, T, Hkv, D)
            gate = 3 * torch.sigmoid(
                self.ve_gate(x[..., : self.ve_gate_channels])
            )  # (B, T, Hkv)  # range (0, 3)
            v = v + gate.unsqueeze(-1) * ve  # (B, T, Hkv, D)

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        q, k = (
            apply_rotary_emb(q, cos, sin),
            apply_rotary_emb(k, cos, sin),
        )  # q: (B, T, H, D), k: (B, T, Hkv, D)
        q, k = norm(q), norm(k)  # q: (B, T, H, D), k: (B, T, Hkv, D)  # QK norm
        q = q * 1.15  # (B, T, H, D)
        k = k * 1.15  # (B, T, Hkv, D)

        # Flash Attention (FA3 on Hopper+, PyTorch SDPA fallback elsewhere)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None:
            # Training: causal attention with optional sliding window
            y = flash_attn.flash_attn_func(
                q, k, v, causal=True, window_size=window_size
            )  # (B, T, H, D)
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q,
                k_cache,
                v_cache,
                k=k,
                v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
            )  # (B, T, H, D)
            # Advance position after last layer processes
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)  # (B, T, C)  where C = H*D = n_embd
        y = self.c_proj(y)  # (B, T, C)
        return y


class MambaLayer(nn.Module):
    """Minimal Mamba-style mixer with input-dependent selective state updates."""

    def __init__(
        self,
        n_embd: int,
        expand: int = 2,
        d_conv: int = 4,
    ) -> None:
        super().__init__()
        assert expand >= 1
        assert d_conv >= 2
        self.n_embd = n_embd
        self.inner_dim = n_embd * expand
        self.in_proj = Linear(n_embd, 2 * self.inner_dim, bias=False)
        self.conv1d = nn.Conv1d(
            self.inner_dim,
            self.inner_dim,
            kernel_size=d_conv,
            groups=self.inner_dim,
            padding=d_conv - 1,
            bias=False,
        )
        self.dt_proj = Linear(self.inner_dim, self.inner_dim, bias=False)
        self.out_proj = Linear(self.inner_dim, n_embd, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.inner_dim))
        self.D = nn.Parameter(torch.ones(self.inner_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)  ->  (B, T, C)
        B, T, _ = x.shape

        xz = self.in_proj(x)  # (B, T, 2*inner)
        x_main, z = xz.chunk(2, dim=-1)  # each: (B, T, inner)

        x_conv = self.conv1d(x_main.transpose(1, 2))[..., :T].transpose(
            1, 2
        )  # (B, T, inner)
        x_conv = F.silu(x_conv)

        dt = F.softplus(self.dt_proj(x_conv)) + 1e-4  # (B, T, inner)
        a = -torch.exp(self.A_log).to(dtype=x.dtype)  # (inner,)
        d = self.D.to(dtype=x.dtype)  # (inner,)

        state = x.new_zeros(B, self.inner_dim)  # (B, inner)
        ys = []
        for t in range(T):
            u_t = x_conv[:, t, :]  # (B, inner)
            dt_t = dt[:, t, :]  # (B, inner)
            alpha = torch.exp(a.unsqueeze(0) * dt_t)  # (B, inner)
            state = alpha * state + (1.0 - alpha) * u_t
            y_t = state * torch.sigmoid(z[:, t, :]) + d.unsqueeze(0) * u_t
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, T, inner)
        return self.out_proj(y)  # (B, T, C)


class LegacyMLP(nn.Module):
    def __init__(self, model_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = 4 * model_dim if hidden_dim is None else hidden_dim
        self.c_fc = Linear(model_dim, hidden_dim, bias=False)
        self.c_proj = Linear(hidden_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)  ->  (B, T, C)
        x = self.c_fc(x)  # (B, T, 4*C)
        x = F.relu(x).square()  # (B, T, 4*C)
        x = self.c_proj(x)  # (B, T, C)
        return x


class MLP(nn.Module):
    def __init__(self, model_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = 4 * model_dim if hidden_dim is None else hidden_dim
        self.gate_proj = Linear(model_dim, hidden_dim, bias=False)
        self.up_proj = Linear(model_dim, hidden_dim, bias=False)
        self.down_proj = Linear(hidden_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)  ->  (B, T, C)
        gate = F.silu(self.gate_proj(x))  # (B, T, 4*C)
        up = self.up_proj(x)  # (B, T, 4*C)
        return self.down_proj(gate * up)  # (B, T, C)


class MoE(nn.Module):
    def __init__(
        self,
        n_experts: int,
        top_k: int,
        model_dim: int,
        expert_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.model_dim = model_dim
        if expert_hidden_dim is None:
            expert_hidden_dim = 4 * model_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.experts = nn.ModuleList(
            [MLP(model_dim, hidden_dim=expert_hidden_dim) for _ in range(n_experts)]
        )
        self.gate = Linear(model_dim, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)  ->  (B, T, C)
        B, T, C = x.size()

        # Flatten: (B, T, C) -> (B*T, C)
        x_flat = x.view(-1, C)

        # Compute gating scores: (B*T, n_experts)
        gate_logits = self.gate(x_flat)
        gate_logits = gate_logits.float()  # Use float32 for numerical stability

        # Apply softmax and select top-k
        gate_probs = F.softmax(gate_logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
        # Normalize top-k probs to sum to 1 for each token
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # Initialize output
        output = torch.zeros_like(x_flat)

        # Dispatch: top_k_indices[:, k] is the *expert id* for the k-th largest gate prob,
        # not the slot index. For each expert e, add contribution from every slot where
        # that expert was selected.
        for e in range(self.n_experts):
            for k in range(self.top_k):
                mask = top_k_indices[:, k] == e
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output = self.experts[e](expert_input)
                    output[mask] += top_k_probs[mask, k].unsqueeze(-1) * expert_output

        return output.view(B, T, C)


class AttentionAndMLPBlock(nn.Module):
    """Causal self-attention + dense SwiGLU MLP (standard transformer FFN)."""

    def __init__(self, config: LegacyGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        kv_cache: Any,
    ) -> torch.Tensor:
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class MoEBlock(nn.Module):
    """Same attention path as :class:`AttentionAndMLPBlock`, but a mixture-of-experts FFN."""

    def __init__(self, config: LegacyGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.moe = MoE(
            config.n_experts,
            config.moe_top_k,
            config.n_embd,
            expert_hidden_dim=config.moe_expert_hidden_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        kv_cache: Any,
    ) -> torch.Tensor:
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.moe(norm(x))
        return x


class LatentMoEBlock(nn.Module):
    """
    Same attention path as :class:`AttentionAndMLPBlock`, with latent-space MoE FFN.
    This block owns all latent MoE weights directly:
    down projection -> top-k MoE in latent dim -> up projection.
    """

    def __init__(self, config: LegacyGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.latent_moe_dim = config.latent_moe_dim
        self.down_proj = Linear(config.n_embd, self.latent_moe_dim, bias=False)
        self.moe = MoE(
            config.n_experts,
            config.moe_top_k,
            self.latent_moe_dim,
            expert_hidden_dim=config.moe_expert_hidden_dim,
        )
        self.up_proj = Linear(self.latent_moe_dim, config.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        kv_cache: Any,
    ) -> torch.Tensor:
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x_lat = self.down_proj(norm(x))
        x = x + self.up_proj(self.moe(x_lat))
        return x


class Block(nn.Module):
    """Default transformer block used by LegacyGPT (attention + dense MLP)."""

    def __init__(self, config: LegacyGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = LegacyMLP(config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        kv_cache: Any,
    ) -> torch.Tensor:
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


# Backward-compat alias for older imports/usages.
Expert = MLP
