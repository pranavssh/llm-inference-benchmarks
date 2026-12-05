#!/usr/bin/env python3
"""vLLM Benchmark Suite for Part 1 (Single-GPU LLM Inference Math).

Drives a running vLLM OpenAI-compatible server (http://localhost:8000) and outputs
ready-to-paste Markdown tables matching [BENCHMARK #2], [BENCHMARK #3], and [BENCHMARK #4]
for Part 1 of "The Mathematics Behind LLM Inference" (https://pranavssh.in/collections/math/llm-inference-part-1-single-gpu-math/).

Requires: httpx (installed automatically with vllm; or `pip install httpx`).

Usage:
  # Benchmark #2 (Single-request TTFT/TPOT vs theoretical floor, S_p in 512, 2048, 4096)
  python3 vllm_benchmark_suite.py --exp 2a --gpu g4

  # Benchmark #3 (Prefix caching ON/OFF & block size 16/32; scrapes vLLM /metrics)
  python3 vllm_benchmark_suite.py --exp 3 --label "Prefix Cache ON (P=16)"

  # Benchmark #4 (Concurrency sweep 1..128 + SLA Goodput check)
  python3 vllm_benchmark_suite.py --exp 4 --concurrencies 1,4,16,32,64,128
  python3 vllm_benchmark_suite.py --exp 4 --concurrencies 1 --label "1 (--enforce-eager)"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
import uuid

import httpx

# Public dense BF16 datasheet specs: (peak_tflops, mem_bw_gbs)
GPU_PRESETS: dict[str, tuple[float, float]] = {
    "l4": (121.0, 300.0),
    "g4": (500.0, 1597.0),
    "h100": (989.0, 3350.0),
}

# Llama-3.1-8B BF16 architecture constants (matches Section 3 of index.md)
LLAMA8B_WEIGHT_BYTES_GB = 16.06       # 8.0303B * 2 bytes
LLAMA8B_NON_EMB_PARAMS = 6.9793e9     # 32 layers
LLAMA8B_LAYERS = 32
LLAMA8B_HIDDEN = 4096


def theoretical_llama8b_floors(prompt_len: int, gpu: str) -> tuple[float, float]:
    """Return (TTFT_min_ms, TPOT_min_ms) for Llama-3.1-8B BF16."""
    peak_tflops, bw_gbs = GPU_PRESETS[gpu]
    linear_flops = 2.0 * prompt_len * LLAMA8B_NON_EMB_PARAMS
    attn_flops = LLAMA8B_LAYERS * 2.0 * (prompt_len ** 2) * LLAMA8B_HIDDEN
    total_tflops = (linear_flops + attn_flops) / 1e12
    ttft_min_ms = (total_tflops / peak_tflops) * 1e3
    tpot_min_ms = (LLAMA8B_WEIGHT_BYTES_GB / bw_gbs) * 1e3
    return ttft_min_ms, tpot_min_ms


import random


def make_prompt_tokens(target_tokens: int, shared_prefix_tokens: int = 0) -> list[int]:
    """Build an exact-length list of valid non-special token IDs for vLLM /v1/completions.

    Passing integer token IDs avoids BPE expansion drift (where synthetic strings can
    tokenize into 5-7x more tokens than expected) and guarantees exact S_p and exact
    shared prefix lengths for prefix-caching benchmarks.
    """
    tokens: list[int] = []
    if shared_prefix_tokens > 0:
        # Deterministic shared prefix token IDs (safe mid-vocab range, avoids BOS/EOS)
        tokens.extend(2000 + (i % 5000) for i in range(shared_prefix_tokens))

    remaining = max(1, target_tokens - len(tokens))
    rng = random.Random(uuid.uuid4().int)
    tokens.extend(rng.randint(8000, 28000) for _ in range(remaining))
    return tokens


async def send_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: list[int],
    max_tokens: int,
) -> dict[str, float]:
    """Send one streaming completion request and measure TTFT, TPOT, and output tokens."""
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    token_times: list[float] = []

    async with client.stream("POST", url, json=payload, timeout=300.0) as resp:
        if resp.status_code >= 400:
            err_body = (await resp.aread()).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status_code} from {url}: {err_body}")
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            now = time.perf_counter()
            chunk = json.loads(data)
            choices = chunk.get("choices") or []
            if choices and choices[0].get("text"):
                if t_first is None:
                    t_first = now
                token_times.append(now)

    t_end = time.perf_counter()
    if t_first is None or len(token_times) < 2:
        raise RuntimeError(f"Received insufficient streamed tokens ({len(token_times)})")

    ttft_ms = (t_first - t_start) * 1e3
    decode_tokens = len(token_times) - 1
    tpot_ms = ((t_end - t_first) / decode_tokens) * 1e3
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "output_tokens": float(len(token_times)),
        "total_s": t_end - t_start,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def scrape_vllm_metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    """Scrape vLLM Prometheus /metrics for prefix cache hit rate & KV cache usage."""
    resp = await client.get(f"{base_url.rstrip('/')}/metrics", timeout=10.0)
    resp.raise_for_status()
    text = resp.text

    def sum_metric(pattern: str) -> float:
        total = 0.0
        for m in re.finditer(pattern, text, re.MULTILINE):
            total += float(m.group(1))
        return total

    hits = sum_metric(r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")
    queries = sum_metric(r"^vllm:prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")
    # vLLM v0.6+ uses kv_cache_usage_perc; older versions used gpu_cache_usage_perc
    cache_usage = sum_metric(r"^vllm:(?:kv|gpu)_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")
    return {"hits": hits, "queries": queries, "cache_usage_perc": cache_usage * 100.0}


async def run_batch(
    base_url: str,
    model: str,
    concurrency: int,
    num_requests: int,
    prompt_len: int,
    output_len: int,
    shared_prefix_len: int = 0,
) -> tuple[list[dict[str, float]], float, dict[str, float]]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 16)
    async with httpx.AsyncClient(limits=limits) as client:
        before_m = await scrape_vllm_metrics(client, base_url)
        peak_cache_usage = before_m["cache_usage_perc"]

        async def worker():
            nonlocal peak_cache_usage
            async with sem:
                prompt = make_prompt_tokens(prompt_len, shared_prefix_len)
                res = await send_streaming_request(client, base_url, model, prompt, output_len)
                return res

        async def poll_cache():
            nonlocal peak_cache_usage
            while True:
                try:
                    m = await scrape_vllm_metrics(client, base_url)
                    peak_cache_usage = max(peak_cache_usage, m["cache_usage_perc"])
                except Exception:
                    pass
                await asyncio.sleep(0.5)

        poller = asyncio.create_task(poll_cache())
        t0 = time.perf_counter()
        results = await asyncio.gather(*[worker() for _ in range(num_requests)])
        elapsed_s = time.perf_counter() - t0
        poller.cancel()
        after_m = await scrape_vllm_metrics(client, base_url)

    dhits = max(0.0, after_m["hits"] - before_m["hits"])
    dqueries = max(0.0, after_m["queries"] - before_m["queries"])
    hit_rate = (dhits / dqueries * 100.0) if dqueries > 0 else 0.0
    return results, elapsed_s, {"hit_rate_perc": hit_rate, "peak_cache_usage_perc": peak_cache_usage}


async def run_exp_2a(args: argparse.Namespace) -> None:
    print(f"### `[BENCHMARK #2]` Measured Single-Request TTFT & TPOT vs. Theoretical Floor ({args.gpu.upper()})\n")
    print("| Prompt Len ($S_p$) | Theoretical $\\text{TTFT}_{\\min}$ | Measured Median TTFT | Effective MFU | Theoretical $\\text{TPOT}_{\\min}$ | Measured Median TPOT | Effective BW % |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for sp in (512, 2048, 4096):
        # Warmup 1 request
        await run_batch(args.base_url, args.model, 1, 1, sp, 32)
        results, _, _ = await run_batch(args.base_url, args.model, 1, args.num_requests, sp, args.output_len)
        med_ttft = statistics.median(r["ttft_ms"] for r in results)
        med_tpot = statistics.median(r["tpot_ms"] for r in results)
        ttft_min, tpot_min = theoretical_llama8b_floors(sp, args.gpu)
        mfu_pct = (ttft_min / med_ttft) * 100.0 if med_ttft > 0 else 0.0
        bw_pct = (tpot_min / med_tpot) * 100.0 if med_tpot > 0 else 0.0
        print(
            f"| {sp:,} | {ttft_min:.1f} ms | {med_ttft:.1f} ms | {mfu_pct:.1f}% | "
            f"{tpot_min:.2f} ms | {med_tpot:.2f} ms | {bw_pct:.1f}% |"
        )
    print()


async def run_exp_3(args: argparse.Namespace) -> None:
    shared_len = 2048
    total_prompt_len = 2304  # 2048 shared prefix + 256 unique user tokens
    # 1 warmup pass to populate prefix cache when enabled
    await run_batch(args.base_url, args.model, 1, 1, total_prompt_len, 32, shared_prefix_len=shared_len)
    results, _, m = await run_batch(
        args.base_url, args.model, args.concurrency, args.num_requests,
        total_prompt_len, args.output_len, shared_prefix_len=shared_len,
    )
    med_ttft = statistics.median(r["ttft_ms"] for r in results)
    p99_ttft = percentile([r["ttft_ms"] for r in results], 99)

    print("### `[BENCHMARK #3]` Prefix Caching & Block Utilization Row\n")
    print("| Configuration | Shared Prefix Len | Median TTFT | p99 TTFT | `gpu_prefix_cache_hit_rate` | `gpu_cache_usage_perc` |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| {args.label} | {shared_len:,} tok | {med_ttft:.1f} ms | {p99_ttft:.1f} ms | "
        f"{m['hit_rate_perc']:.1f}% | {m['peak_cache_usage_perc']:.1f}% |"
    )
    print()


async def run_exp_4(args: argparse.Namespace) -> None:
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    print("### `[BENCHMARK #4]` Concurrency Sweep, Goodput & CUDA Graph Tax\n")
    print("| Max Concurrency | Output Throughput (tok/s) | Median TTFT | p99 TTFT | Median TPOT | p99 TPOT | Meets SLA? |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    for c in concurrencies:
        num_reqs = max(args.num_requests, c * 2)
        await run_batch(args.base_url, args.model, min(c, 4), min(c, 4), args.prompt_len, 16)
        results, elapsed_s, _ = await run_batch(
            args.base_url, args.model, c, num_reqs, args.prompt_len, args.output_len
        )
        total_out = sum(r["output_tokens"] for r in results)
        tok_s = total_out / elapsed_s if elapsed_s > 0 else 0.0
        ttfts = [r["ttft_ms"] for r in results]
        tpots = [r["tpot_ms"] for r in results]
        med_ttft, p99_ttft = statistics.median(ttfts), percentile(ttfts, 99)
        med_tpot, p99_tpot = statistics.median(tpots), percentile(tpots, 99)
        meets_sla = "Yes" if (p99_ttft <= args.sla_ttft_ms and p99_tpot <= args.sla_tpot_ms) else "No"
        row_label = args.label if (args.label and len(concurrencies) == 1) else str(c)
        print(
            f"| {row_label} | {tok_s:,.1f} | {med_ttft:.1f} ms | {p99_ttft:.1f} ms | "
            f"{med_tpot:.2f} ms | {p99_tpot:.2f} ms | {meets_sla} |"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1 vLLM Benchmark Suite")
    parser.add_argument("--exp", choices=("2a", "3", "4"), required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--gpu", choices=("l4", "g4", "h100"), default="g4")
    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--num-requests", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrency for exp 3")
    parser.add_argument("--concurrencies", default="1,4,16,32,64,128", help="Comma-separated list for exp 4")
    parser.add_argument("--sla-ttft-ms", type=float, default=500.0)
    parser.add_argument("--sla-tpot-ms", type=float, default=30.0)
    parser.add_argument("--label", default="", help="Custom row label for exp 3 or single-row exp 4")
    args = parser.parse_args()

    if args.exp == "2a":
        asyncio.run(run_exp_2a(args))
    elif args.exp == "3":
        if not args.label:
            args.label = "Prefix Cache ON (`P=16`)"
        asyncio.run(run_exp_3(args))
    elif args.exp == "4":
        asyncio.run(run_exp_4(args))


if __name__ == "__main__":
    main()
