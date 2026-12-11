"""PyTorch reference and analytical byte accounting for Fused QK-RMSNorm + RoPE."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def effective_bytes(m: int, n_heads: int, head_dim: int, elem_bytes: int = 2) -> int:
    """Return minimum HBM traffic (bytes) for one fused QK-RMSNorm + RoPE pass.

    Counts:
      - Read x:        m * n_heads * head_dim * elem_bytes
      - Write y:       m * n_heads * head_dim * elem_bytes
      - Read weight:   head_dim * elem_bytes
      - Read pos:      m * 8  (int64)
      - Read cos/sin:  2 * m * (head_dim // 2) * 4 = m * head_dim * 4  (fp32)
    """
    if m < 0 or n_heads < 0 or head_dim <= 0 or head_dim % 2 != 0 or elem_bytes <= 0:
        raise ValueError(
            f"Invalid shape/bytes: m={m}, n_heads={n_heads}, head_dim={head_dim}, elem_bytes={elem_bytes}"
        )
    return (
        2 * m * n_heads * head_dim * elem_bytes
        + head_dim * elem_bytes
        + m * 8
        + m * head_dim * 4
    )


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 500000.0,
    device: str | torch.device = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 NeoX half-split RoPE (cos, sin) tables of shape [max_seq_len, head_dim // 2]."""
    import torch

    if max_seq_len <= 0 or head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"Expected positive max_seq_len and even head_dim, got {max_seq_len}, {head_dim}")

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs).contiguous(), torch.sin(freqs).contiguous()


def fused_rmsnorm_rope_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """PyTorch eager reference for Fused QK-RMSNorm + NeoX half-split RoPE.

    Shapes:
      x:         [M, n_heads, head_dim] (fp16 or bf16)
      weight:    [head_dim]             (same dtype as x)
      cos_cache: [max_seq_len, head_dim // 2] (fp32)
      sin_cache: [max_seq_len, head_dim // 2] (fp32)
      positions: [M]                    (int64 / int32)
    """
    import torch

    if x.ndim != 3:
        raise ValueError(f"Expected 3D x [M, n_heads, head_dim], got shape {tuple(x.shape)}")
    m, _, head_dim = x.shape
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive and even, got {head_dim}")
    half = head_dim // 2
    if weight.shape != (head_dim,):
        raise ValueError(f"Expected weight shape ({head_dim},), got {tuple(weight.shape)}")
    if cos_cache.ndim != 2 or cos_cache.shape[1] != half:
        raise ValueError(f"Expected cos_cache shape [max_seq_len, {half}], got {tuple(cos_cache.shape)}")
    if sin_cache.shape != cos_cache.shape:
        raise ValueError(f"Expected sin_cache shape {tuple(cos_cache.shape)}, got {tuple(sin_cache.shape)}")
    if positions.shape != (m,):
        raise ValueError(f"Expected positions shape ({m},), got {tuple(positions.shape)}")

    if m == 0 or x.shape[1] == 0:
        return torch.empty_like(x)

    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = x_f32 * inv_rms * weight.to(torch.float32)

    x1 = x_norm[..., :half]
    x2 = x_norm[..., half:]
    pos = positions.to(torch.int64)
    cos = cos_cache[pos].unsqueeze(1)
    sin = sin_cache[pos].unsqueeze(1)

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


def make_compiled_ref(dynamic: bool = True):
    """Return a lazily compiled torch.compile wrapper around fused_rmsnorm_rope_ref."""
    import torch

    return torch.compile(fused_rmsnorm_rope_ref, dynamic=dynamic)
