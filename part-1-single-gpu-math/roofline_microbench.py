#!/usr/bin/env python3
"""Roofline & KV-Cache microbenchmarks for Part 1 (Single-GPU LLM Inference Math).

Outputs ready-to-paste Markdown tables matching Benchmark #1 in Part 1 of "The Mathematics Behind LLM Inference":
  - Empirical Memory Bandwidth (B_mem) via L2-busting device-to-device copy
  - Empirical Dense BF16/FP16 GEMM Peak (F_peak) via large square matmul
  - Empirical Ridge Point (I* = F_peak / B_mem)

Optional --sweep flag also prints:
  - Llama-3.1-8B GEMM/GEMV arithmetic intensity sweep (T = 1..2048)
  - Llama-3.1-8B GQA decode attention scaling sweep

Usage:
  python3 roofline_microbench.py --dtype bf16
  python3 roofline_microbench.py --dtype bf16 --sweep
"""

from __future__ import annotations

import argparse
import torch
import torch.nn.functional as F

# Public dense BF16/FP16 Tensor Core peak TFLOPS & VRAM bandwidth (GB/s)
GPU_SPECS: dict[str, tuple[float, float]] = {
    "H100": (989.0, 3350.0),
    "RTX PRO 6000": (500.0, 1597.0),
    "A100": (312.0, 2039.0),
    "L40S": (362.0, 864.0),
    "L4": (121.0, 300.0),
}


def detect_gpu_spec() -> tuple[str, float, float]:
    name = torch.cuda.get_device_name(0)
    # Match longest key first so "L40S" matches before "L4"
    for key in sorted(GPU_SPECS.keys(), key=len, reverse=True):
        if key.lower() in name.lower():
            tflops, bw = GPU_SPECS[key]
            return name, tflops, bw
    return name, 0.0, 0.0


def time_cuda_fn(fn, warmup: int = 20, iters: int = 100) -> float:
    """Return median latency in milliseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def measure_memory_bandwidth(size_mb: int = 512) -> float:
    """Measure sustained VRAM bandwidth (GB/s) using a tensor >> L2 cache."""
    # 512 MB per tensor => 1024 MB (read + write) per copy, well above 50-128 MB L2
    num_elems = (size_mb * 1024 * 1024) // 4
    src = torch.empty(num_elems, device="cuda", dtype=torch.float32)
    dst = torch.empty(num_elems, device="cuda", dtype=torch.float32)
    src.fill_(1.0)

    ms = time_cuda_fn(lambda: dst.copy_(src), warmup=15, iters=60)
    total_bytes = 2.0 * src.numel() * src.element_size()  # 1 read + 1 write
    bw_gbs = (total_bytes / (ms / 1e3)) / 1e9
    del src, dst
    torch.cuda.empty_cache()
    return bw_gbs


def measure_peak_gemm(dtype: torch.dtype, dim: int = 8192) -> float:
    """Measure sustained dense GEMM peak throughput (TFLOPS)."""
    a = torch.randn((dim, dim), device="cuda", dtype=dtype)
    b = torch.randn((dim, dim), device="cuda", dtype=dtype)

    ms = time_cuda_fn(lambda: torch.matmul(a, b), warmup=15, iters=50)
    flops = 2.0 * dim * dim * dim
    tflops = (flops / (ms / 1e3)) / 1e12
    del a, b
    torch.cuda.empty_cache()
    return tflops


def print_benchmark_1(dtype: torch.dtype, dtype_label: str) -> None:
    gpu_name, spec_tflops, spec_bw = detect_gpu_spec()
    meas_bw = measure_memory_bandwidth()
    meas_tflops = measure_peak_gemm(dtype)
    meas_ridge = (meas_tflops * 1e3) / meas_bw if meas_bw > 0 else 0.0

    spec_ridge = (spec_tflops * 1e3) / spec_bw if (spec_tflops > 0 and spec_bw > 0) else 0.0
    bw_util = f"{(meas_bw / spec_bw) * 100:.1f}%" if spec_bw > 0 else "N/A"
    tf_util = f"{(meas_tflops / spec_tflops) * 100:.1f}%" if spec_tflops > 0 else "N/A"
    spec_bw_s = f"{spec_bw:,.0f} GB/s" if spec_bw > 0 else "Unknown"
    spec_tf_s = f"{spec_tflops:,.0f} TFLOPS" if spec_tflops > 0 else "Unknown"
    spec_ridge_s = f"{spec_ridge:.1f} FLOPs/B" if spec_ridge > 0 else "Unknown"

    print(f"### `[BENCHMARK #1]` Empirical vs. Datasheet Roofline ({gpu_name}, {dtype_label})\n")
    print("| Metric | Datasheet Spec | Measured on GCP VM | Utilization (% of Spec) |")
    print("| :--- | ---: | ---: | ---: |")
    print(f"| Memory Bandwidth ($B_{{\\text{{mem}}}}$) | {spec_bw_s} | {meas_bw:,.1f} GB/s | {bw_util} |")
    print(f"| Dense {dtype_label} GEMM Peak ($F_{{\\text{{peak}}}}$) | {spec_tf_s} | {meas_tflops:,.1f} TFLOPS | {tf_util} |")
    print(f"| Ridge Point ($I^*$) | {spec_ridge_s} | {meas_ridge:.1f} FLOPs/B | — |")
    print()


def run_gemm_sweep(
    dtype: torch.dtype,
    dtype_label: str,
    k_dim: int = 4096,
    n_dim: int = 14336,  # Llama-3.1-8B SwiGLU up/gate projection
    tokens_list: tuple[int, ...] = (1, 8, 32, 128, 256, 512, 2048, 4096),
) -> None:
    gpu_name, peak_tflops, peak_bw_gbs = detect_gpu_spec()
    b = 2  # bytes per BF16/FP16 element

    print(f"### Supplementary: Llama-3.1-8B Linear Layer Roofline Sweep ({gpu_name}, {dtype_label})")
    print(f"*(Projection: `[T, {k_dim}] x [{k_dim}, {n_dim}]`)*\n")
    print("| Tokens $T$ | Arithmetic Intensity $I$ | Theoretical Floor (ms) | Measured (ms) | Achieved TFLOPS | Achieved BW (GB/s) | % of Roofline |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    w = torch.randn((n_dim, k_dim), device="cuda", dtype=dtype)
    for t in tokens_list:
        x = torch.randn((t, k_dim), device="cuda", dtype=dtype)
        flops = 2.0 * t * k_dim * n_dim
        bytes_moved = float(b * (t * k_dim + k_dim * n_dim + t * n_dim))
        ai = flops / bytes_moved

        ms = time_cuda_fn(lambda: F.linear(x, w), warmup=15, iters=60)
        sec = ms / 1e3
        achieved_tflops = (flops / sec) / 1e12
        achieved_bw = (bytes_moved / sec) / 1e9

        if peak_tflops > 0 and peak_bw_gbs > 0:
            roof_tflops = min(peak_tflops, (ai * peak_bw_gbs) / 1e3)
            floor_ms = (flops / (roof_tflops * 1e12)) * 1e3
            pct_roof = f"{(achieved_tflops / roof_tflops) * 100.0:.1f}%"
            floor_str = f"{floor_ms:.4f}"
        else:
            floor_str, pct_roof = "N/A", "N/A"

        print(f"| {t:,} | {ai:.2f} | {floor_str} | {ms:.4f} | {achieved_tflops:.2f} | {achieved_bw:.1f} | {pct_roof} |")
    del w
    torch.cuda.empty_cache()
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1 Single-GPU LLM Inference Roofline Microbenchmark")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--sweep", action="store_true", help="Also run Llama-3.1-8B GEMM/GEMV token sweep")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run this script on a GPU VM (e.g., GCP G4, L4, or H100).")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    dtype_label = "BF16" if args.dtype == "bf16" else "FP16"

    print_benchmark_1(dtype, dtype_label)
    if args.sweep:
        run_gemm_sweep(dtype, dtype_label)


if __name__ == "__main__":
    main()
