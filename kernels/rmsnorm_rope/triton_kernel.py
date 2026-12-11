"""Triton implementation of Fused QK-RMSNorm + NeoX Half-Split RoPE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_rope_kernel(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    y_ptr,
    stride_xm,
    stride_xh,
    stride_ym,
    stride_yh,
    stride_cos_m,
    stride_sin_m,
    n_heads,
    eps,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    # One program per (token, head) row; cast to int64 before indexing large activations.
    row_id = tl.program_id(0).to(tl.int64)
    m_idx = row_id // n_heads
    h_idx = row_id % n_heads

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_DIM

    x_base = x_ptr + m_idx * stride_xm + h_idx * stride_xh
    y_base = y_ptr + m_idx * stride_ym + h_idx * stride_yh

    # Single HBM read of x split into NeoX halves; out-of-bounds lanes zeroed cleanly.
    x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)

    ss = tl.sum(x1 * x1 + x2 * x2, axis=0)
    inv_rms = tl.rsqrt(ss / (2.0 * HALF_DIM) + eps)

    w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)

    pos = tl.load(pos_ptr + m_idx).to(tl.int64)
    cos = tl.load(cos_ptr + pos * stride_cos_m + offs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + pos * stride_sin_m + offs, mask=mask, other=0.0).to(tl.float32)

    n1 = x1 * inv_rms * w1
    n2 = x2 * inv_rms * w2
    y1 = n1 * cos - n2 * sin
    y2 = n2 * cos + n1 * sin

    out_dtype = y_ptr.dtype.element_ty
    tl.store(y_base + offs, y1.to(out_dtype), mask=mask)
    tl.store(y_base + HALF_DIM + offs, y2.to(out_dtype), mask=mask)


def triton_fused_rmsnorm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Launch Triton Fused QK-RMSNorm + RoPE kernel on CUDA tensors."""
    if not (
        x.is_cuda
        and weight.is_cuda
        and cos_cache.is_cuda
        and sin_cache.is_cuda
        and positions.is_cuda
    ):
        raise ValueError("All inputs must be CUDA tensors")
    if not (
        x.device
        == weight.device
        == cos_cache.device
        == sin_cache.device
        == positions.device
    ):
        raise ValueError("All inputs must reside on the same CUDA device")
    if x.ndim != 3:
        raise ValueError(f"Expected 3D x [M, n_heads, head_dim], got {tuple(x.shape)}")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Expected fp16 or bf16 x, got {x.dtype}")

    m, n_heads, head_dim = x.shape
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive and even, got {head_dim}")
    half = head_dim // 2

    if weight.shape != (head_dim,) or weight.dtype != x.dtype:
        raise ValueError(f"Expected weight shape ({head_dim},) with dtype {x.dtype}")
    if cos_cache.ndim != 2 or cos_cache.shape[1] != half or cos_cache.dtype != torch.float32:
        raise ValueError(f"Expected fp32 cos_cache shape [max_seq_len, {half}]")
    if sin_cache.shape != cos_cache.shape or sin_cache.dtype != torch.float32:
        raise ValueError(f"Expected fp32 sin_cache shape {tuple(cos_cache.shape)}")
    if positions.shape != (m,):
        raise ValueError(f"Expected positions shape ({m},), got {tuple(positions.shape)}")

    x = x.contiguous()
    weight = weight.contiguous()
    cos_cache = cos_cache.contiguous()
    sin_cache = sin_cache.contiguous()
    positions = positions.to(torch.int64).contiguous()

    if m == 0 or n_heads == 0:
        return torch.empty_like(x)

    y = torch.empty_like(x)
    block_half = max(16, triton.next_power_of_2(half))
    num_warps = 1 if block_half <= 64 else (2 if block_half <= 128 else 4)

    grid = (m * n_heads,)
    _fused_rmsnorm_rope_kernel[grid](
        x,
        weight,
        cos_cache,
        sin_cache,
        positions,
        y,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        cos_cache.stride(0),
        sin_cache.stride(0),
        n_heads,
        eps,
        HALF_DIM=half,
        BLOCK_HALF=block_half,
        num_warps=num_warps,
    )
    return y
