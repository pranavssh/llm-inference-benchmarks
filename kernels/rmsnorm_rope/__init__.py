"""Fused QK-RMSNorm + NeoX Half-Split RoPE across PyTorch, Triton, and CUDA."""

from __future__ import annotations

from .reference import (
    build_rope_cache,
    effective_bytes,
    fused_rmsnorm_rope_ref,
    make_compiled_ref,
)

__all__ = [
    "build_rope_cache",
    "cuda_fused_rmsnorm_rope_v0",
    "cuda_fused_rmsnorm_rope_v1",
    "effective_bytes",
    "fused_rmsnorm_rope_ref",
    "make_compiled_ref",
    "triton_fused_rmsnorm_rope",
]


def __getattr__(name: str):
    if name == "triton_fused_rmsnorm_rope":
        from .triton_kernel import triton_fused_rmsnorm_rope

        return triton_fused_rmsnorm_rope
    if name in ("cuda_fused_rmsnorm_rope_v0", "cuda_fused_rmsnorm_rope_v1"):
        from . import cuda_loader

        return getattr(cuda_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
