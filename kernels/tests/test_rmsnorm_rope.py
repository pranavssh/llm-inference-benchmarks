"""Unit and CUDA numerical parity tests for Fused QK-RMSNorm + RoPE."""

from __future__ import annotations

import math

import pytest
from common import format_markdown_table, lookup_gpu_spec
from rmsnorm_rope.reference import effective_bytes

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    import triton  # noqa: F401

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _has_cuda() -> bool:
    return torch is not None and torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Pure-Python offline tests (run on CPU devbox without torch or GPU)
# ---------------------------------------------------------------------------


def test_effective_bytes_matches_formula() -> None:
    m, n_heads, head_dim, elem_bytes = 32, 32, 128, 2
    expected = (
        2 * m * n_heads * head_dim * elem_bytes  # read x + write y
        + head_dim * elem_bytes  # read weight
        + m * 8  # read int64 positions
        + m * head_dim * 4  # read fp32 cos & sin (2 * head_dim // 2 * 4)
    )
    assert effective_bytes(m, n_heads, head_dim, elem_bytes=elem_bytes) == expected
    assert effective_bytes(0, 32, 128, elem_bytes=2) == 256


def test_lookup_gpu_spec_all_targets() -> None:
    assert lookup_gpu_spec("NVIDIA L4") == (121.0, 300.0, "sm_89")
    assert lookup_gpu_spec("NVIDIA L40S") == (362.0, 864.0, "sm_89")
    assert lookup_gpu_spec("NVIDIA RTX PRO 6000 Blackwell") == (500.0, 1597.0, "sm_120")
    assert lookup_gpu_spec("NVIDIA H100 80GB HBM3") == (989.0, 3350.0, "sm_90")
    assert lookup_gpu_spec("NVIDIA A100-SXM4-80GB") == (312.0, 2039.0, "sm_80")
    assert lookup_gpu_spec("Unknown Accelerator") == (0.0, 0.0, "")


def test_format_markdown_table() -> None:
    table = format_markdown_table(
        headers=["Impl", "Latency"],
        rows=[["v0", "10.5"], ["v1", "4.2"]],
        alignments=["left", "right"],
    )
    expected = (
        "| Impl | Latency |\n"
        "| :--- | ---: |\n"
        "| v0 | 10.5 |\n"
        "| v1 | 4.2 |"
    )
    assert table == expected

    with pytest.raises(ValueError, match="columns"):
        format_markdown_table(["A", "B"], [["only_one"]])


# ---------------------------------------------------------------------------
# PyTorch CPU reference tests
# ---------------------------------------------------------------------------


def test_rope_cache_shapes_and_unit_norm() -> None:
    pt = pytest.importorskip("torch")
    from rmsnorm_rope.reference import build_rope_cache

    cos_cache, sin_cache = build_rope_cache(max_seq_len=256, head_dim=128, device="cpu")
    assert cos_cache.shape == (256, 64)
    assert sin_cache.shape == (256, 64)
    assert cos_cache.dtype == pt.float32
    assert sin_cache.dtype == pt.float32

    norm_sq = cos_cache.pow(2) + sin_cache.pow(2)
    pt.testing.assert_close(norm_sq, pt.ones_like(norm_sq), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_reference_matches_manual_loop(dtype_name: str) -> None:
    pt = pytest.importorskip("torch")
    from rmsnorm_rope.reference import build_rope_cache, fused_rmsnorm_rope_ref

    dtype = getattr(pt, dtype_name)
    m, n_heads, head_dim = 3, 4, 8
    half = head_dim // 2
    eps = 1e-6

    gen = pt.Generator().manual_seed(7)
    x = pt.randn((m, n_heads, head_dim), dtype=dtype, generator=gen)
    weight = pt.randn((head_dim,), dtype=dtype, generator=gen)
    cos_cache, sin_cache = build_rope_cache(max_seq_len=32, head_dim=head_dim, device="cpu")
    positions = pt.tensor([5, 0, 19], dtype=pt.int64)

    out = fused_rmsnorm_rope_ref(x, weight, cos_cache, sin_cache, positions, eps=eps)
    assert out.dtype == dtype
    assert out.shape == x.shape

    x_f32 = x.to(pt.float32)
    w_f32 = weight.to(pt.float32)
    manual = pt.empty_like(x_f32)
    for bi in range(m):
        pos = int(positions[bi].item())
        for hi in range(n_heads):
            row = x_f32[bi, hi]
            mean_sq = sum(float(v) * float(v) for v in row) / head_dim
            inv_rms = 1.0 / math.sqrt(mean_sq + eps)
            normed = [float(row[j]) * inv_rms * float(w_f32[j]) for j in range(head_dim)]
            for j in range(half):
                c = float(cos_cache[pos, j])
                s = float(sin_cache[pos, j])
                manual[bi, hi, j] = normed[j] * c - normed[j + half] * s
                manual[bi, hi, j + half] = normed[j + half] * c + normed[j] * s

    pt.testing.assert_close(out, manual.to(dtype), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# CUDA kernel numerical parity tests (skipped cleanly on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("shape", [(1, 1, 64), (3, 7, 128), (17, 8, 256), (32, 32, 128)])
def test_cuda_and_triton_match_reference(dtype_name: str, shape: tuple[int, int, int]) -> None:
    from rmsnorm_rope.cuda_loader import (
        cuda_fused_rmsnorm_rope_v0,
        cuda_fused_rmsnorm_rope_v1,
    )
    from rmsnorm_rope.reference import build_rope_cache, fused_rmsnorm_rope_ref

    assert torch is not None
    dtype = getattr(torch, dtype_name)
    atol, rtol = (2e-3, 2e-3) if dtype == torch.float16 else (2e-2, 2e-2)

    m, n_heads, head_dim = shape
    max_seq_len = 8192
    gen = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn((m, n_heads, head_dim), device="cuda", dtype=dtype, generator=gen)
    weight = torch.randn((head_dim,), device="cuda", dtype=dtype, generator=gen)
    cos_cache, sin_cache = build_rope_cache(max_seq_len=max_seq_len, head_dim=head_dim, device="cuda")

    # Non-monotonic positions including intentional duplicates across batch rows.
    positions = torch.randint(0, max_seq_len, (m,), device="cuda", dtype=torch.int64, generator=gen)
    if m >= 3:
        positions[0] = positions[-1]

    ref = fused_rmsnorm_rope_ref(x, weight, cos_cache, sin_cache, positions)
    out_v0 = cuda_fused_rmsnorm_rope_v0(x, weight, cos_cache, sin_cache, positions)
    out_v1 = cuda_fused_rmsnorm_rope_v1(x, weight, cos_cache, sin_cache, positions)

    torch.testing.assert_close(out_v0, ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_v1, ref, atol=atol, rtol=rtol)

    if HAS_TRITON:
        from rmsnorm_rope.triton_kernel import triton_fused_rmsnorm_rope

        out_triton = triton_fused_rmsnorm_rope(x, weight, cos_cache, sin_cache, positions)
        torch.testing.assert_close(out_triton, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_zero_batch_edge_case() -> None:
    from rmsnorm_rope.cuda_loader import (
        cuda_fused_rmsnorm_rope_v0,
        cuda_fused_rmsnorm_rope_v1,
    )
    from rmsnorm_rope.reference import build_rope_cache

    assert torch is not None
    x = torch.empty((0, 32, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((128,), device="cuda", dtype=torch.bfloat16)
    cos_cache, sin_cache = build_rope_cache(max_seq_len=64, head_dim=128, device="cuda")
    positions = torch.empty((0,), device="cuda", dtype=torch.int64)

    assert cuda_fused_rmsnorm_rope_v0(x, weight, cos_cache, sin_cache, positions).shape == (0, 32, 128)
    assert cuda_fused_rmsnorm_rope_v1(x, weight, cos_cache, sin_cache, positions).shape == (0, 32, 128)
    if HAS_TRITON:
        from rmsnorm_rope.triton_kernel import triton_fused_rmsnorm_rope

        assert triton_fused_rmsnorm_rope(x, weight, cos_cache, sin_cache, positions).shape == (0, 32, 128)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_cuda_v0_non_pow2_head_dim() -> None:
    from rmsnorm_rope.cuda_loader import cuda_fused_rmsnorm_rope_v0
    from rmsnorm_rope.reference import build_rope_cache, fused_rmsnorm_rope_ref

    assert torch is not None
    m, n_heads, head_dim = 5, 6, 96
    x = torch.randn((m, n_heads, head_dim), device="cuda", dtype=torch.float16)
    weight = torch.randn((head_dim,), device="cuda", dtype=torch.float16)
    cos_cache, sin_cache = build_rope_cache(max_seq_len=128, head_dim=head_dim, device="cuda")
    positions = torch.tensor([11, 2, 99, 2, 47], device="cuda", dtype=torch.int64)

    ref = fused_rmsnorm_rope_ref(x, weight, cos_cache, sin_cache, positions)
    out = cuda_fused_rmsnorm_rope_v0(x, weight, cos_cache, sin_cache, positions)
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)
