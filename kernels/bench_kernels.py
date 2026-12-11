#!/usr/bin/env python3
"""Unified verification, benchmark, and profiling CLI for Track 1 GPU kernels.

Usage examples:
  python3 bench_kernels.py --kernel rmsnorm_rope --dtype bf16
  python3 bench_kernels.py --kernel rmsnorm_rope --mode saturation --flush-l2
  python3 bench_kernels.py --kernel rmsnorm_rope --mode saturation --once --impl cuda_v1
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial

from common import detect_gpu_spec, format_markdown_table, time_cuda_fn
from rmsnorm_rope.reference import (
    build_rope_cache,
    effective_bytes,
    fused_rmsnorm_rope_ref,
    make_compiled_ref,
)

DECODE_BATCHES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
SATURATION_BATCHES: tuple[int, ...] = (1024, 4096, 8192, 16384)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _build_backends(requested_impl: str) -> dict[str, Callable]:
    from rmsnorm_rope.cuda_loader import (
        cuda_fused_rmsnorm_rope_v0,
        cuda_fused_rmsnorm_rope_v1,
    )

    all_names = ("eager", "compile", "triton", "cuda_v0", "cuda_v1")
    targets = all_names if requested_impl == "all" else (requested_impl,)

    backends: dict[str, Callable] = {}
    for name in targets:
        if name == "eager":
            backends[name] = fused_rmsnorm_rope_ref
        elif name == "compile":
            backends[name] = make_compiled_ref()
        elif name == "triton":
            try:
                from rmsnorm_rope.triton_kernel import triton_fused_rmsnorm_rope
            except ImportError as exc:
                if requested_impl == "triton":
                    raise SystemExit(f"Triton requested but unavailable: {exc}") from exc
                print(f"[warn] Skipping triton backend ({exc})")
                continue
            backends[name] = triton_fused_rmsnorm_rope
        elif name == "cuda_v0":
            backends[name] = cuda_fused_rmsnorm_rope_v0
        elif name == "cuda_v1":
            backends[name] = cuda_fused_rmsnorm_rope_v1
        else:
            raise ValueError(f"Unknown implementation: {name}")
    return backends


def _verify_backends(
    backends: dict[str, Callable],
    dtype,
    n_heads: int,
    head_dim: int,
    max_seq_len: int,
) -> None:
    import torch

    atol, rtol = (2e-3, 2e-3) if dtype == torch.float16 else (2e-2, 2e-2)
    gen = torch.Generator(device="cuda").manual_seed(42)
    cos_cache, sin_cache = build_rope_cache(max_seq_len, head_dim, device="cuda")
    weight = torch.randn(head_dim, device="cuda", dtype=dtype, generator=gen)

    # Check both decode-like and odd/partial sub-warp batch sizes.
    for m in (3, 32):
        x = torch.randn((m, n_heads, head_dim), device="cuda", dtype=dtype, generator=gen)
        positions = torch.randint(0, max_seq_len, (m,), device="cuda", dtype=torch.int64, generator=gen)
        ref = fused_rmsnorm_rope_ref(x, weight, cos_cache, sin_cache, positions)
        for name, fn in backends.items():
            if name == "eager":
                continue
            out = fn(x, weight, cos_cache, sin_cache, positions)
            torch.testing.assert_close(
                out,
                ref,
                atol=atol,
                rtol=rtol,
                msg=f"Verification failed for {name} at M={m}, dtype={dtype}",
            )


def _run_sweep(
    title: str,
    m_values: tuple[int, ...],
    backends: dict[str, Callable],
    dtype,
    n_heads: int,
    head_dim: int,
    max_seq_len: int,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    flush_l2: bool,
    once: bool,
    note: str | None = None,
) -> None:
    import torch

    cos_cache, sin_cache = build_rope_cache(max_seq_len, head_dim, device="cuda")
    weight = torch.randn(head_dim, device="cuda", dtype=dtype)
    elem_bytes = 2

    headers = [
        "M",
        "Working Set",
        "Impl",
        "Latency (µs)",
        "Speedup vs Eager",
        "Effective BW (GB/s)",
        "% Peak BW",
    ]
    alignments = ["right", "right", "left", "right", "right", "right", "right"]
    rows: list[list[str]] = []

    run_warmup = 1 if once else warmup
    run_iters = 1 if once else iters

    for m in m_values:
        x = torch.randn((m, n_heads, head_dim), device="cuda", dtype=dtype)
        positions = torch.randint(0, max_seq_len, (m,), device="cuda", dtype=torch.int64)
        eff_b = effective_bytes(m, n_heads, head_dim, elem_bytes=elem_bytes)
        ws_str = _format_bytes(eff_b)

        timings_ms: dict[str, float] = {}
        for name, fn in backends.items():
            nvtx = f"rmsnorm_rope/{name}/M={m}"
            ms = time_cuda_fn(
                partial(fn, x, weight, cos_cache, sin_cache, positions),
                warmup=run_warmup,
                iters=run_iters,
                flush_l2=flush_l2,
                nvtx_label=nvtx,
            )
            timings_ms[name] = ms

        eager_ms = timings_ms.get("eager")
        for name, ms in timings_ms.items():
            us = ms * 1000.0
            bw_gbs = (eff_b / (ms * 1e-3)) / 1e9 if ms > 0 else 0.0
            speedup = f"{eager_ms / ms:.2f}×" if (eager_ms is not None and ms > 0) else "—"
            pct_peak = f"{(bw_gbs / peak_bw_gbs) * 100.0:.1f}%" if peak_bw_gbs > 0 else "N/A"
            rows.append([
                f"{m:,}",
                ws_str,
                name,
                f"{us:.2f}",
                speedup,
                f"{bw_gbs:,.1f}",
                pct_peak,
            ])

        del x, positions
        torch.cuda.empty_cache()

    print(f"### {title}\n")
    print(format_markdown_table(headers, rows, alignments=alignments))
    if note:
        print(f"\n*{note}*")
    print()


def run_rmsnorm_rope(args: argparse.Namespace) -> None:
    import torch

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    gpu_name, _, peak_bw_gbs, sm_arch = detect_gpu_spec()
    backends = _build_backends(args.impl)

    peak_str = f"{peak_bw_gbs:,.0f} GB/s" if peak_bw_gbs > 0 else "Unknown"
    print(
        f"**GPU:** `{gpu_name}` (`{sm_arch}`) | **Datasheet Peak BW:** {peak_str} | "
        f"`dtype={args.dtype}`, `n_heads={args.n_heads}`, `head_dim={args.head_dim}`, "
        f"`flush_l2={args.flush_l2}`, `once={args.once}`\n"
    )

    _verify_backends(backends, dtype, args.n_heads, args.head_dim, args.max_seq_len)

    if args.m is not None:
        m_tuple = (args.m,)
        _run_sweep(
            title=f"Fused QK-RMSNorm + RoPE (M={args.m})",
            m_values=m_tuple,
            backends=backends,
            dtype=dtype,
            n_heads=args.n_heads,
            head_dim=args.head_dim,
            max_seq_len=args.max_seq_len,
            peak_bw_gbs=peak_bw_gbs,
            warmup=args.warmup,
            iters=args.iters,
            flush_l2=args.flush_l2,
            once=args.once,
        )
        return

    if args.mode in ("decode", "all"):
        m_decode = (32,) if args.once else DECODE_BATCHES
        _run_sweep(
            title="Decode Regime (B = 1..32 tokens)",
            m_values=m_decode,
            backends=backends,
            dtype=dtype,
            n_heads=args.n_heads,
            head_dim=args.head_dim,
            max_seq_len=args.max_seq_len,
            peak_bw_gbs=peak_bw_gbs,
            warmup=args.warmup,
            iters=args.iters,
            flush_l2=args.flush_l2,
            once=args.once,
            note="For B = 1..32, working set fits in L2 cache so latency reflects launch and scheduler overhead rather than DRAM ceiling.",
        )

    if args.mode in ("saturation", "all"):
        m_sat = (8192,) if args.once else SATURATION_BATCHES
        _run_sweep(
            title="DRAM Bandwidth Saturation Sweep (T = 1024..16384)",
            m_values=m_sat,
            backends=backends,
            dtype=dtype,
            n_heads=args.n_heads,
            head_dim=args.head_dim,
            max_seq_len=args.max_seq_len,
            peak_bw_gbs=peak_bw_gbs,
            warmup=args.warmup,
            iters=args.iters,
            flush_l2=args.flush_l2,
            once=args.once,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track 1 Custom GPU Kernel Benchmark & Profiling CLI")
    parser.add_argument(
        "--kernel",
        choices=("rmsnorm_rope",),
        default="rmsnorm_rope",
        help="Kernel suite to verify and benchmark",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--n-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument(
        "--mode",
        choices=("decode", "saturation", "all"),
        default="all",
        help="Sweep regime (decode B=1..32, saturation T=1024..16384, or both)",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=None,
        help="Optional single M value overriding --mode sweep lists",
    )
    parser.add_argument(
        "--impl",
        choices=("all", "eager", "compile", "triton", "cuda_v0", "cuda_v1"),
        default="all",
        help="Which implementation(s) to run",
    )
    parser.add_argument(
        "--flush-l2",
        action="store_true",
        help="Flush GPU L2 cache before every timed iteration",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run 1 warmup + 1 NVTX-tagged launch per selected implementation (ideal for ncu)",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            f"PyTorch is required to run benchmarks ({exc}). Install dependencies via `pip install -r requirements.txt`."
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not detected. Run this CLI on a GCP GPU VM (L4, RTX PRO 6000 Blackwell, or H100)."
        )

    if args.kernel == "rmsnorm_rope":
        run_rmsnorm_rope(args)


if __name__ == "__main__":
    main()
