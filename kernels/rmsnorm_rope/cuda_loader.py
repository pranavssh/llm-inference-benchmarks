"""JIT compilation and Python wrappers for the CUDA Fused RMSNorm + RoPE kernels."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@functools.lru_cache(maxsize=1)
def _load_ext():
    from torch.utils.cpp_extension import load

    this_dir = Path(__file__).resolve().parent
    build_dir = this_dir.parent / "build" / "rmsnorm_rope_ext"
    build_dir.mkdir(parents=True, exist_ok=True)
    verbose = os.environ.get("VERBOSE_CUDA_BUILD", "0") == "1"

    # Omit -arch flags so PyTorch targets the live GPU compute capability automatically
    # (works across L4 sm_89, H100 sm_90, and RTX PRO 6000 Blackwell sm_120).
    return load(
        name="rmsnorm_rope_cuda_ext",
        sources=[str(this_dir / "cuda_binding.cu")],
        extra_include_paths=[str(this_dir)],
        extra_cuda_cflags=["-O3", "-lineinfo", "--std=c++17"],
        extra_cflags=["-O3", "-std=c++17"],
        build_directory=str(build_dir),
        verbose=verbose,
    )


def _normalize_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    return (
        x.contiguous(),
        weight.contiguous(),
        cos_cache.contiguous(),
        sin_cache.contiguous(),
        positions.to(torch.int64).contiguous(),
    )


def cuda_fused_rmsnorm_rope_v0(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run Stage 1 naive CUDA kernel (scalar loads + shared-memory tree reduction)."""
    x, weight, cos_cache, sin_cache, positions = _normalize_inputs(
        x, weight, cos_cache, sin_cache, positions
    )
    return _load_ext().fused_rmsnorm_rope_v0(x, weight, cos_cache, sin_cache, positions, eps)


def cuda_fused_rmsnorm_rope_v1(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run Stage 2 optimized CUDA kernel (128-bit vectorized loads + sub-warp shuffle)."""
    x, weight, cos_cache, sin_cache, positions = _normalize_inputs(
        x, weight, cos_cache, sin_cache, positions
    )
    return _load_ext().fused_rmsnorm_rope_v1(x, weight, cos_cache, sin_cache, positions, eps)
