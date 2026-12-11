"""Shared GPU specs, CUDA timing helpers, and Markdown formatting for Track 1 kernels."""

from __future__ import annotations

from collections.abc import Callable, Sequence

# Public dense BF16/FP16 Tensor Core peak TFLOPS, VRAM bandwidth (GB/s), and SM arch.
GPU_SPECS: dict[str, tuple[float, float, str]] = {
    "H100": (989.0, 3350.0, "sm_90"),
    "RTX PRO 6000": (500.0, 1597.0, "sm_120"),
    "A100": (312.0, 2039.0, "sm_80"),
    "L40S": (362.0, 864.0, "sm_89"),
    "L4": (121.0, 300.0, "sm_89"),
}


def lookup_gpu_spec(gpu_name: str) -> tuple[float, float, str]:
    """Return (peak_tflops, peak_bw_gbs, default_arch) for a GPU name string."""
    lowered = gpu_name.lower()
    # Match longest key first so "L40S" matches before "L4".
    for key in sorted(GPU_SPECS.keys(), key=len, reverse=True):
        if key.lower() in lowered:
            return GPU_SPECS[key]
    return 0.0, 0.0, ""


def detect_gpu_spec() -> tuple[str, float, float, str]:
    """Query active CUDA device name, datasheet specs, and compute capability."""
    import torch

    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    tflops, bw_gbs, _ = lookup_gpu_spec(name)
    return name, tflops, bw_gbs, f"sm_{major}{minor}"


class L2Flusher:
    """Evicts GPU L2 cache lines between timed iterations using a 256 MB buffer."""

    def __init__(self, size_mb: int = 256) -> None:
        import torch

        if size_mb <= 0:
            raise ValueError("size_mb must be positive")
        # 256 MB exceeds L4 (48 MB), H100 (50 MB), and RTX PRO 6000 (96-128 MB) L2 caches.
        self._buf = torch.empty(size_mb * 1024 * 1024, device="cuda", dtype=torch.uint8)

    def flush(self) -> None:
        self._buf.zero_()


def time_cuda_fn(
    fn: Callable[[], object],
    warmup: int = 20,
    iters: int = 100,
    flush_l2: bool = False,
    nvtx_label: str | None = None,
) -> float:
    """Return median kernel latency in milliseconds using CUDA events."""
    import torch

    if iters <= 0:
        raise ValueError("iters must be positive")

    flusher = L2Flusher() if flush_l2 else None
    try:
        for _ in range(warmup):
            if flusher is not None:
                flusher.flush()
            fn()
        torch.cuda.synchronize()

        times_ms: list[float] = []
        if nvtx_label is not None:
            torch.cuda.nvtx.range_push(nvtx_label)
        try:
            for _ in range(iters):
                if flusher is not None:
                    flusher.flush()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                torch.cuda.synchronize()
                times_ms.append(start.elapsed_time(end))
        finally:
            if nvtx_label is not None:
                torch.cuda.nvtx.range_pop()
    finally:
        if flusher is not None:
            del flusher

    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def _normalize_alignment(spec: str) -> str:
    token = spec.strip().lower()
    if token in ("left", "l", ":---", "---"):
        return ":---"
    if token in ("right", "r", "---:"):
        return "---:"
    if token in ("center", "c", ":---:"):
        return ":---:"
    raise ValueError(f"Unsupported column alignment: {spec!r}")


def format_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignments: Sequence[str] | None = None,
) -> str:
    """Format headers and string rows as a GitHub-Flavored Markdown table."""
    if not headers:
        raise ValueError("headers must not be empty")
    n_cols = len(headers)
    if alignments is None:
        align_tokens = [":---"] * n_cols
    else:
        if len(alignments) != n_cols:
            raise ValueError(f"Expected {n_cols} alignments, got {len(alignments)}")
        align_tokens = [_normalize_alignment(a) for a in alignments]

    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(align_tokens) + " |",
    ]
    for row in rows:
        if len(row) != n_cols:
            raise ValueError(f"Expected {n_cols} columns in row, got {len(row)}")
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)
